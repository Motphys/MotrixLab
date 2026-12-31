# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Exact sampled-window transport, including resets and borrowed-buffer reuse."""

import gymnasium as gym
import numpy as np
import pytest
import torch
from motrix_rl_appo.collector import ChunkCollector, collector_metadata
from motrix_rl_appo.config import AppoCfg
from motrix_rl_appo.history import ChunkHistory
from motrix_rl_appo.transport import CollectorMetadata, chunk_schema, take_chunk

from motrix_env_core.manager.observations import (
    ObservationGroupEntry,
    ObservationManager,
    ObservationTermEntry,
)
from motrix_env_core.manager.resolver import ObservationTermCall
from motrix_env_core.observations import EnvObs
from motrix_env_core.rl.env import ArrayEnvState
from motrix_rl.transport.ring import HostTransitionRing


def _unused_observe() -> None:
    pass


def _history_group(name: str, size: int, history: int) -> ObservationGroupEntry:
    call = ObservationTermCall(_unused_observe, (), group=name, name="state")
    entry = ObservationTermEntry("state", call, size, history)
    return ObservationGroupEntry(name, (entry,), size)


class RecordingActor:
    is_recurrent = False
    memory_size = 0

    def __init__(self) -> None:
        self.inputs: list[torch.Tensor] = []

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.inputs.append(obs.clone())
        return obs[:, -1:], obs[:, -1], obs[:, -1:]


class RecordingCritic:
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.sum(dim=-1)


class NoisyHistoryEnv:
    num_envs = 3
    action_space = gym.spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32)

    def __init__(self, history: int, value_history: int | None) -> None:
        groups = {"policy": _history_group("policy", 2, history)}
        if value_history is not None:
            groups["value"] = _history_group("value", 3, value_history)
        self.manager = ObservationManager(groups, self.num_envs)
        self.observation_spec = self.manager.spec
        self.generator = torch.Generator().manual_seed(315)
        self.publishers = {name: self.manager.group_publisher(name) for name in groups}
        self.frames = EnvObs({name: torch.empty(self.num_envs, group.size) for name, group in groups.items()})
        self.manager.bind_observe_kernel(self.publish)
        self.index = 0
        self.critic_inputs: list[torch.Tensor] = []

    def observe(self, output: EnvObs) -> None:
        for value in output.groups.values():
            value.copy_(torch.randn(value.shape, generator=self.generator))

    def publish(self, output: EnvObs) -> None:
        self.observe(self.frames)
        for name, publisher in self.publishers.items():
            publisher((self.frames[name],), output[name])

    def _make_state(self, done: torch.Tensor) -> ArrayEnvState:
        return ArrayEnvState(
            self.manager.observation,
            torch.ones(self.num_envs),
            done,
            torch.zeros_like(done),
            torch.zeros(self.num_envs, dtype=torch.long),
        )

    def reset(self) -> ArrayEnvState:
        self.manager.reset(torch.arange(self.num_envs))
        self.manager.commit()
        self.state = self._make_state(torch.zeros(self.num_envs, dtype=torch.bool))
        return self.state

    def step(self, actions: torch.Tensor) -> ArrayEnvState:
        self.critic_inputs.append(self.manager.observation.value_or_policy.clone())
        self.index += 1
        # A different lane resets at each step, including at chunk boundaries.
        done = (torch.arange(self.num_envs) + self.index) % 3 == 0
        self.manager.begin_step()
        self.manager.reset(done.nonzero().flatten())
        self.manager.commit()
        return self._make_state(done)


@pytest.mark.parametrize("steps,history,value_history", [(4, 3, 2), (2, 7, 5), (3, 4, None), (3, 1, 1)])
def test_sampled_noisy_windows_survive_chunks_and_lane_resets(
    steps: int, history: int, value_history: int | None
) -> None:
    env = NoisyHistoryEnv(history, value_history)
    env.reset()
    actor = RecordingActor()
    collector = ChunkCollector(env, actor, RecordingCritic(), AppoCfg(rollout_steps=steps), torch.device("cpu"))
    dims = collector.dims
    spec = env.observation_spec
    schema = chunk_schema(
        steps,
        spec.policy.frame_space.shape[0],
        spec.value_or_policy.frame_space.shape[0],
        dims.action_dim,
        critic_history=dims.critic_history,
        critic_uses_policy=value_history is None,
    )
    chunk_history = ChunkHistory(history, dims.critic_history, value_history is None)
    ring = HostTransitionRing(schema, 1, env.num_envs)
    for chunk_index in range(3):
        chunk, *_ = collector.collect()
        if value_history is None:
            assert "critic_obs" not in chunk
        assert ring.push(chunk)
        expected_endpoint = env.manager.observation.value_or_policy.clone()
        batch = take_chunk(ring, torch.device("cpu"), chunk_history)
        # Reuse both the collector carrier and the ring slot before inspecting
        # the learner-owned result, exposing hidden aliases to either storage.
        for value in chunk.values():
            value.zero_()
        start = chunk_index * steps
        expected_obs = torch.stack(actor.inputs[start : start + steps])
        expected_critic = torch.stack(env.critic_inputs[start : start + steps])
        assert torch.equal(batch["obs"], expected_obs)
        assert torch.equal(batch["critic_obs"], expected_critic)
        assert torch.equal(batch["last_critic_obs"], expected_endpoint)
        assert batch["obs"].is_contiguous()
        assert batch["critic_obs"].is_contiguous()
        if value_history is None:
            assert batch["critic_obs"] is batch["obs"]


@pytest.mark.parametrize("value_history", [None, 1, 4])
def test_stacked_timeout_uses_full_owned_pre_action_critic(value_history: int | None) -> None:
    class TimeoutEnv(NoisyHistoryEnv):
        def step(self, actions: torch.Tensor) -> ArrayEnvState:
            starting_obs = self.manager.observation
            state = super().step(actions)
            # Invalidate the public borrowed starting output, not just the
            # alternate endpoint buffer used by ObservationManager.
            for value in starting_obs.groups.values():
                value.fill_(1000)
            return ArrayEnvState(
                state.obs,
                state.reward,
                torch.zeros(3, dtype=torch.bool),
                torch.ones(3, dtype=torch.bool),
                state.episode_steps,
            )

    env = TimeoutEnv(5, value_history)
    env.reset()
    cfg = AppoCfg(rollout_steps=4)
    cfg.algorithm.gamma = 0.5
    collector = ChunkCollector(env, RecordingActor(), RecordingCritic(), cfg, torch.device("cpu"))
    for _ in range(2):
        chunk, returns, *_ = collector.collect()
        expected = torch.stack(env.critic_inputs[-cfg.rollout_steps :], dim=1).sum(dim=-1)
        torch.testing.assert_close(chunk["rewards"], 1 + 0.5 * expected)
        assert returns == [1.0] * (cfg.rollout_steps * env.num_envs)


def test_short_chunks_preserve_owned_history_and_boundary_last_done() -> None:
    # H > T requires carrying frames from multiple chunks. A final done resets
    # only the matching lane on the next chunk, not the final sampled window.
    history = ChunkHistory(obs_history=5, critic_history=3)
    expected_windows = [
        [[[1, 1, 1, 1, 1], [10, 10, 10, 10, 10]], [[1, 1, 1, 1, 2], [10, 10, 10, 10, 20]]],
        [[[1, 1, 1, 2, 3], [30, 30, 30, 30, 30]], [[4, 4, 4, 4, 4], [30, 30, 30, 30, 40]]],
        [[[4, 4, 4, 4, 5], [30, 30, 30, 40, 50]], [[4, 4, 4, 5, 6], [30, 30, 40, 50, 60]]],
    ]
    chunk_dones = [
        [[False, False], [False, True]],
        [[True, False], [False, False]],
        [[False, False], [False, False]],
    ]
    for index, (windows, dones) in enumerate(zip(expected_windows, chunk_dones, strict=True)):
        frames = torch.tensor(
            [[[2 * index + 1], [10 * (2 * index + 1)]], [[2 * index + 2], [10 * (2 * index + 2)]]],
            dtype=torch.float32,
        )
        batch = {"obs": frames, "critic_obs": frames * 100, "dones": torch.tensor(dones)}
        assert history.reconstruct(batch) is None
        expected = torch.tensor(windows, dtype=torch.float32)
        torch.testing.assert_close(batch["obs"], expected)
        torch.testing.assert_close(batch["critic_obs"], expected[:, :, -3:] * 100)
        # Neither reconstructed batches nor their original frame/done storage
        # may be retained as borrowed state by the learner's history object.
        frames.fill_(-1)
        for value in batch.values():
            value.fill_(True if value.dtype == torch.bool else -1)


@pytest.mark.parametrize("critic_uses_policy", [False, True])
def test_history_one_schema_remains_direct(critic_uses_policy: bool) -> None:
    schema = chunk_schema(4, 2, 2 if critic_uses_policy else 3, 1, critic_uses_policy=critic_uses_policy)
    assert schema.fields[0].per_env_shape == (4, 2)
    ring = HostTransitionRing(schema, 1, 2)
    chunk = {field.name: torch.ones(schema.slot_shape(field, 2), dtype=field.dtype) for field in schema.fields}
    assert ring.push(chunk)
    history = ChunkHistory(critic_uses_policy=critic_uses_policy)
    batch = take_chunk(ring, torch.device("cpu"), history)
    assert batch.keys() == chunk.keys() | {"critic_obs"}
    assert torch.equal(batch["obs"], chunk["obs"].transpose(0, 1))
    policy, critic = batch["obs"], batch["critic_obs"]
    history.reconstruct(batch)
    assert batch["obs"] is policy
    assert batch["critic_obs"] is critic
    if critic_uses_policy:
        assert critic is policy


@pytest.mark.parametrize("dims", [(5, 4, 1, 2, 1), (4, 4, 1, 0, 1)])
def test_history_metadata_rejects_invalid_stack_dimensions(dims: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="multiples"):
        CollectorMetadata(*dims)


@pytest.mark.parametrize("name", ["policy", "value"])
def test_appo_rejects_nonflattened_history_before_inferring_network_dimensions(name: str) -> None:
    env = NoisyHistoryEnv(3, 2)
    group = _history_group(name, 2, 3)
    entry = group.terms[0]
    env.observation_spec.groups[name] = ObservationGroupEntry(
        name, (ObservationTermEntry(entry.name, entry.call, entry.size, 3, False),), 2
    ).observation_spec
    with pytest.raises(ValueError, match="flat vector observations"):
        collector_metadata(env)
