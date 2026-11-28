# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Exact sampled-window transport, including resets and borrowed-buffer reuse."""

import gymnasium as gym
import numpy as np
import pytest
import torch
from motrix_rl_appo.collector import ChunkCollector
from motrix_rl_appo.config import AppoCfg
from motrix_rl_appo.history import reconstruct_history
from motrix_rl_appo.transport import CollectorMetadata, chunk_schema, take_chunk

from motrix_env_core.array.env import ArrayEnvState, EnvObs
from motrix_env_core.manager.observations import ObservationGroupEntry, ObservationManager
from motrix_rl.transport.ring import HostTransitionRing


class RecordingActor:
    def __init__(self) -> None:
        self.inputs: list[torch.Tensor] = []

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.inputs.append(obs.clone())
        return obs[:, -1:], obs[:, -1]


class RecordingCritic:
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.sum(dim=-1)


class NoisyHistoryEnv:
    num_envs = 3
    action_space = gym.spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32)

    def __init__(self, history: int, value_history: int | None) -> None:
        groups = {"policy": ObservationGroupEntry("policy", (), 2, history)}
        if value_history is not None:
            groups["value"] = ObservationGroupEntry("value", (), 3, value_history)
        self.manager = ObservationManager(groups, self.num_envs)
        self.observation_spec = self.manager.spec
        self.generator = torch.Generator().manual_seed(315)
        self.manager.bind_observe_kernel(self.observe)
        self.index = 0
        self.critic_inputs: list[torch.Tensor] = []

    def observe(self, output: EnvObs) -> None:
        for value in output.groups.values():
            value.copy_(torch.randn(value.shape, generator=self.generator))

    def state(self, done: torch.Tensor) -> ArrayEnvState:
        return ArrayEnvState(
            self.manager.observation,
            torch.ones(self.num_envs),
            done,
            torch.zeros_like(done),
            torch.zeros(self.num_envs, dtype=torch.long),
        )

    def initialize(self) -> ArrayEnvState:
        self.manager.publish_reset(torch.arange(self.num_envs))
        return self.state(torch.zeros(self.num_envs, dtype=torch.bool))

    def step(self, actions: torch.Tensor) -> ArrayEnvState:
        self.critic_inputs.append(self.manager.observation.value_or_policy.clone())
        self.index += 1
        # A different lane resets at each step, including at chunk boundaries.
        done = (torch.arange(self.num_envs) + self.index) % 3 == 0
        self.manager.begin_step()
        # Preview draws additional noise but must not enter the carried history.
        self.manager.preview(torch.tensor([0, 2]))
        self.manager.reset(done.nonzero().flatten())
        self.manager.commit()
        return self.state(done)


@pytest.mark.parametrize("steps,history,value_history", [(4, 3, 2), (2, 7, 5), (3, 4, None), (3, 1, 1)])
def test_sampled_noisy_windows_survive_chunks_and_lane_resets(
    steps: int, history: int, value_history: int | None
) -> None:
    env = NoisyHistoryEnv(history, value_history)
    actor = RecordingActor()
    collector = ChunkCollector(env, actor, RecordingCritic(), AppoCfg(rollout_steps=steps), torch.device("cpu"))
    dims = collector.dims
    ring = HostTransitionRing(chunk_schema(steps, dims), 1, env.num_envs)
    for chunk_index in range(3):
        chunk, *_ = collector.collect()
        if value_history is None:
            assert "critic_obs" not in chunk
        assert ring.push(chunk)
        expected_endpoint = env.manager.observation.value_or_policy.clone()
        batch = take_chunk(ring, torch.device("cpu"), dims)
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


def test_stacked_timeout_uses_full_owned_pre_action_critic(caplog) -> None:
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

    env = TimeoutEnv(5, 4)
    cfg = AppoCfg(rollout_steps=1)
    cfg.algorithm.gamma = 0.5
    collector = ChunkCollector(env, RecordingActor(), RecordingCritic(), cfg, torch.device("cpu"))
    expected = collector.state.obs.value_or_policy.sum(dim=-1).clone()
    chunk, *_ = collector.collect()
    assert torch.equal(chunk["rewards"][:, 0], 1 + 0.5 * expected)
    assert "pre-action V(s_t)" in caplog.text


def test_initial_prefix_keeps_independent_actual_padding() -> None:
    # A chunk can start with any existing window: never invent its padding from
    # the newest frame, even when H exceeds the complete rollout length.
    prefix = torch.tensor([[[1.1], [8.1]], [[2.2], [9.2]], [[3.3], [10.3]], [[4.4], [11.4]]])
    frames = torch.tensor([[[5.5], [12.5]], [[6.6], [13.6]]])
    dones = torch.tensor([[False, True], [False, False]])
    result = reconstruct_history(frames, prefix, dones)
    expected = torch.tensor(
        [
            [[1.1, 2.2, 3.3, 4.4, 5.5], [8.1, 9.2, 10.3, 11.4, 12.5]],
            [[2.2, 3.3, 4.4, 5.5, 6.6], [13.6, 13.6, 13.6, 13.6, 13.6]],
        ]
    )
    assert torch.equal(result, expected)


def test_history_one_schema_has_no_prefix_and_remains_direct() -> None:
    dims = CollectorMetadata(2, 3, 1)
    schema = chunk_schema(4, dims)
    assert schema.fields[0].per_env_shape == (4, 2)
    assert schema.fields[1].per_env_shape == (4, 3)
    ring = HostTransitionRing(schema, 1, 2)
    chunk = {field.name: torch.ones(schema.slot_shape(field, 2), dtype=field.dtype) for field in schema.fields}
    assert ring.push(chunk)
    batch = take_chunk(ring, torch.device("cpu"), dims)
    assert batch.keys() == chunk.keys()
    assert torch.equal(batch["obs"], chunk["obs"].transpose(0, 1))


@pytest.mark.parametrize("dims", [(5, 4, 1, 2, 1), (4, 4, 1, 0, 1)])
def test_history_metadata_rejects_invalid_stack_dimensions(dims: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="multiples"):
        CollectorMetadata(*dims)
