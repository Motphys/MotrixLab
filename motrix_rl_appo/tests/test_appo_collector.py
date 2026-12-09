# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import threading
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext

import gymnasium as gym
import numpy as np
import pytest
import torch
from motrix_rl_appo.collector import ChunkCollector, CollectorWorker, env_perf_timings, publish_chunk
from motrix_rl_appo.config import AppoCfg
from motrix_rl_appo.history import ChunkHistory
from motrix_rl_appo.transport import CollectorConnection, chunk_schema, take_chunk

from motrix_env_core.array.env import ArrayEnvState, EnvObs, FinalObs
from motrix_env_core.metrics import CollectedMetrics, EpisodeMetricBatch, MetricSummary
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.perf import Perf
from motrix_rl.log.timing import TimingScope
from motrix_rl.transport.ring import HostTransitionRing


class FakeActor:
    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return obs * 10, obs[:, 0] * -2


class FakeCritic:
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, 0]


class FakeEnv:
    device = torch.device("cpu")
    device_context = staticmethod(nullcontext)
    num_envs = 3
    action_space = gym.spaces.Box(-1000, 1000, (1,), dtype=np.float32)
    observation_spec = ObservationSpec(
        {
            "policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32)),
            "value": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (1,), dtype=np.float32)),
        }
    )

    def __init__(self, missing_final: bool = False) -> None:
        self.obs = torch.tensor([[1.0], [2.0], [3.0]])
        self.value = self.obs + 10
        self.missing_final = missing_final
        self.actions: list[torch.Tensor] = []
        self.initialize_calls = 0
        self.metric_totals = torch.zeros(3, dtype=torch.float64)
        self.metric_counts = torch.zeros(3, dtype=torch.int64)

    def initialize(self) -> ArrayEnvState:
        self.initialize_calls += 1
        self.state = self._make_state(torch.zeros(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool))
        return self.state

    def _make_state(
        self, terminated: torch.Tensor, truncated: torch.Tensor, final: FinalObs | None = None
    ) -> ArrayEnvState:
        return ArrayEnvState(
            EnvObs({"policy": self.obs, "value": self.value}),
            torch.ones(3),
            terminated,
            truncated,
            torch.zeros(3, dtype=torch.long),
            final_obs=final,
            episode_metrics={"test": EpisodeMetricBatch(self.metric_totals, self.metric_counts)},
        )

    def step(self, actions: torch.Tensor) -> ArrayEnvState:
        self.actions.append(actions.clone())
        self.metric_totals.zero_()
        self.metric_counts.zero_()
        self.metric_totals[0] = 1.0
        self.metric_counts[0] = 1
        # Deliberately overwrite all borrowed buffers, exposing late obs copies.
        self.obs.add_(1)
        self.value.add_(1)
        terminated = torch.tensor([False, True, False])
        truncated = torch.tensor([False, True, True])
        # Compact ids are deliberately not sorted; value != policy.
        final = FinalObs(
            torch.tensor([2, 1]),
            EnvObs({"policy": torch.tensor([[99.0], [98.0]]), "value": torch.tensor([[7.0], [9.0]])}),
        )
        return self._make_state(terminated, truncated, None if self.missing_final else final)


@pytest.mark.parametrize("ending", ["stop", "publish_stop", "collect_error", "publish_error", "first_error"])
def test_worker_affinity_preserves_real_chunks_and_restores_before_cleanup(monkeypatch, ending: str) -> None:
    from motrix_rl_appo.config import NetworkCfg

    from motrix_rl_appo import collector as collector_module

    stop = threading.Event()
    active = False
    affinity_entries = []
    collect_affinities = []
    published = []
    reports = []
    cleanup = []
    env = FakeEnv()
    env.perf = Perf()
    ring = HostTransitionRing(chunk_schema(1, 1, 1, 1), 3, env.num_envs)
    connection = CollectorConnection(ring, None, [])

    class FakeEnvSpec:
        def make(self, *, num_envs: int, seed: int) -> FakeEnv:
            return env

    class RuntimeContext:
        @contextmanager
        def cpu_affinity(self) -> Iterator[None]:
            nonlocal active
            affinity_entries.append(len(collect_affinities))
            active = True
            try:
                yield
            finally:
                active = False

    class Startup:
        def send(self, dims) -> None:
            assert not active

        def poll(self, timeout: float) -> bool:
            return True

        def recv(self) -> CollectorConnection:
            return connection

        def close(self) -> None:
            assert not active
            cleanup.append("startup")

    class Metrics:
        def put(self, report) -> None:
            assert active
            reports.append(report)
            if len(reports) == 2:
                stop.set()

        def cancel_join_thread(self) -> None:
            assert not active
            cleanup.append("metrics_cancel")

        def close(self) -> None:
            assert not active
            cleanup.append("metrics_close")

    class Receiver:
        loaded_version = 4
        version = 5

        def maybe_load(self, modules, norms, flat) -> None:
            pass

    collect = ChunkCollector.collect

    def tracked_collect(self):
        collect_affinities.append(active)
        if ending == "first_error" or (ending == "collect_error" and len(collect_affinities) == 2):
            raise RuntimeError("collection failed")
        return collect(self)

    def tracked_publish(ring, chunk, stop, timeout: float) -> bool:
        assert active
        if ending == "publish_error" and published:
            raise RuntimeError("publication failed")
        if ending == "publish_stop" and published:
            stop.set()
        success = publish_chunk(ring, chunk, stop, timeout)
        if success:
            published.append({name: value.clone() for name, value in chunk.items()})
        return success

    monkeypatch.setattr(collector_module, "ArrayEnv", FakeEnv)
    monkeypatch.setattr(collector_module, "weight_receiver_for", lambda *args: Receiver())
    monkeypatch.setattr(ChunkCollector, "collect", tracked_collect)
    monkeypatch.setattr(collector_module, "publish_chunk", tracked_publish)
    cfg = AppoCfg(actor=NetworkCfg(hidden_dims=[4]), critic=NetworkCfg(hidden_dims=[4]), rollout_steps=1)
    worker = CollectorWorker(FakeEnvSpec(), env.num_envs, 1, cfg, "cpu", stop, Startup(), Metrics())
    if "error" in ending:
        with pytest.raises(RuntimeError, match="failed"):
            worker.run(RuntimeContext())
    else:
        worker.run(RuntimeContext())
    assert not active
    assert cleanup[-3:] == ["startup", "metrics_cancel", "metrics_close"]
    assert collect_affinities == ([False] if ending == "first_error" else [False, True])
    assert affinity_entries == ([] if ending == "first_error" else [1])
    expected_count = 0 if ending == "first_error" else 2 if ending == "stop" else 1
    assert len(published) == len(reports) == expected_count
    assert len(env.actions) == (1 if ending == "collect_error" else 0 if ending == "first_error" else 2)
    for index, (chunk, report) in enumerate(zip(published, reports, strict=True)):
        assert chunk["obs"][0, 0, 0] == index + 1
        assert report.returns == [1.0, 1.0]
        assert report.lengths == [1, 1]
        assert (report.weight_version, report.published_version) == (4, 5)


def test_collector_reuses_initialized_state_without_resampling_reset() -> None:
    env = FakeEnv()
    initial = env.initialize()
    collector = ChunkCollector(env, FakeActor(), FakeCritic(), AppoCfg(rollout_steps=2), torch.device("cpu"))
    assert env.initialize_calls == 1
    assert collector.state is initial is env.state
    torch.testing.assert_close(collector.state.obs.policy, torch.tensor([[1.0], [2.0], [3.0]]))


def test_env_perf_timings_preserve_totals_and_calls_for_repeated_and_conditional_scopes() -> None:
    now = [0]
    env = FakeEnv()
    env.perf = Perf(enabled=True, clock=lambda: now[0])
    assert env_perf_timings(env) == ()
    for step in range(2):
        with env.perf.scope("step"):
            for _ in range(2):
                with env.perf.scope("physics"):
                    with env.perf.scope("solve"):
                        now[0] += 500_000_000
                    now[0] += 500_000_000
            if step == 0:
                with env.perf.scope("reset"):
                    now[0] += 2_000_000_000
    with env.perf.scope("initialize"):
        now[0] += 3_000_000_000

    # Keep totals and actual invocation counts: consumers choose one common
    # root denominator instead of independently averaging each child.
    assert env_perf_timings(env) == (
        TimingScope(
            "step",
            6.0,
            2,
            (TimingScope("physics", 4.0, 4, (TimingScope("solve", 2.0, 4),)), TimingScope("reset", 2.0, 1)),
        ),
        TimingScope("initialize", 3.0, 1),
    )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.integration), pytest.param("mps", marks=pytest.mark.integration)],
)
@pytest.mark.parametrize(
    "execution",
    [
        "eager",
        pytest.param("compile", marks=pytest.mark.integration),
        pytest.param("cuda_graph", marks=pytest.mark.integration),
    ],
)
def test_chunk_alignment_timeout_and_endpoint(device: str, execution: str) -> None:
    if device != "cpu":
        available = torch.cuda.is_available() if device == "cuda" else torch.backends.mps.is_available()
        if not available:
            pytest.skip(f"{device} unavailable")
    cfg = AppoCfg(rollout_steps=2)
    cfg.algorithm.gamma = 0.5
    cfg.algorithm.execution = execution
    env = FakeEnv()
    env.initialize()
    collector = ChunkCollector(env, FakeActor(), FakeCritic(), cfg, torch.device(device))
    chunk, returns, lengths, metrics, _ = collector.collect()
    assert metrics == CollectedMetrics(episodes={"test": MetricSummary(2.0, 2)})
    torch.testing.assert_close(chunk["obs"][:, :, 0], torch.tensor([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]))
    torch.testing.assert_close(chunk["critic_obs"], chunk["obs"] + 10)
    torch.testing.assert_close(chunk["actions"], chunk["obs"] * 10)
    torch.testing.assert_close(chunk["behaviour_logp"], -2 * chunk["obs"][:, :, 0])
    torch.testing.assert_close(chunk["rewards"], torch.tensor([[1.0, 1.0], [1.0, 1.0], [4.5, 4.5]]))
    torch.testing.assert_close(chunk["last_critic_obs"][:, 0], torch.tensor([13.0, 14.0, 15.0]))
    assert chunk["dones"].tolist() == [[False, False], [True, True], [True, True]]
    assert returns == [1.0, 1.0, 1.0, 1.0]
    assert lengths == [1, 1, 1, 1]
    assert torch.equal(env.actions[0], chunk["actions"][:, 0])
    # Storage survives further env writes, including endpoint.
    env.obs.add_(100)
    env.value.add_(100)
    assert chunk["last_critic_obs"][0, 0] == 13


def test_chunk_episode_deltas_are_consumed_and_unfinished_returns_cross_chunks() -> None:
    class DelayedEnv(FakeEnv):
        def step(self, actions: torch.Tensor) -> ArrayEnvState:
            self.actions.append(actions.clone())
            self.metric_totals.zero_()
            self.metric_counts.zero_()
            done = torch.full((3,), len(self.actions) == 3, dtype=torch.bool)
            return self._make_state(done, torch.zeros(3, dtype=torch.bool))

    env = DelayedEnv()
    env.initialize()
    collector = ChunkCollector(env, FakeActor(), FakeCritic(), AppoCfg(rollout_steps=2), torch.device("cpu"))
    _, returns, lengths, _, _ = collector.collect()
    assert returns == [] and lengths == []
    _, returns, lengths, _, _ = collector.collect()
    assert returns == [3.0] * 3 and lengths == [3] * 3
    _, returns, lengths, _, _ = collector.collect()
    assert returns == [] and lengths == []


def test_borrowed_carrier_reuse_only_after_publication() -> None:
    cfg = AppoCfg(rollout_steps=2)
    env = FakeEnv()
    env.initialize()
    collector = ChunkCollector(env, FakeActor(), FakeCritic(), cfg, torch.device("cpu"))
    ring = HostTransitionRing(chunk_schema(2, 1, 1, 1), 2, 3)
    first, *_ = collector.collect()
    pointers = {name: value.data_ptr() for name, value in first.items()}
    expected = {name: value.clone() for name, value in first.items()}
    assert publish_chunk(ring, first, threading.Event(), 1)
    second, *_ = collector.collect()
    assert {name: value.data_ptr() for name, value in second.items()} == pointers
    assert publish_chunk(ring, second, threading.Event(), 1)
    history = ChunkHistory()
    owned = take_chunk(ring, torch.device("cpu"), history)
    for name, value in expected.items():
        if name != "last_critic_obs":
            value = value.transpose(0, 1).contiguous()
        torch.testing.assert_close(owned[name], value)
    next_chunk = take_chunk(ring, torch.device("cpu"), history)
    torch.testing.assert_close(next_chunk["obs"], owned["obs"] + 2)
    assert all(value.device.type == "cpu" for value in second.values())


def test_timeout_without_final_obs_uses_owned_pre_action_value_and_warns_once(caplog) -> None:
    cfg = AppoCfg(rollout_steps=2)
    cfg.algorithm.gamma = 0.5
    env = FakeEnv(missing_final=True)
    env.initialize()
    collector = ChunkCollector(env, FakeActor(), FakeCritic(), cfg, torch.device("cpu"))
    chunk, returns, _, _, _ = collector.collect()
    # Row2 is timeout-only: start values13,14, not overwritten next values14,15.
    # Row1 is both terminated and truncated and must never bootstrap.
    torch.testing.assert_close(chunk["rewards"], torch.tensor([[1.0, 1.0], [1.0, 1.0], [7.5, 8.0]]))
    assert returns == [1.0, 1.0, 1.0, 1.0]
    collector.collect()
    assert sum("pre-action V(s_t)" in record.message for record in caplog.records) == 1


def test_partial_final_observations_remain_a_contract_error() -> None:
    class IncompleteFinalEnv(FakeEnv):
        def step(self, actions: torch.Tensor) -> ArrayEnvState:
            state = super().step(actions)
            final = FinalObs(torch.tensor([1]), EnvObs({"policy": torch.zeros(1, 1), "value": torch.zeros(1, 1)}))
            return self._make_state(state.terminated, state.truncated, final)

    env = IncompleteFinalEnv()
    env.initialize()
    collector = ChunkCollector(env, FakeActor(), FakeCritic(), AppoCfg(rollout_steps=1), torch.device("cpu"))
    with pytest.raises(RuntimeError, match="do not cover"):
        collector.collect()


def test_reward_terms_are_chunk_means_and_do_not_leak_between_chunks() -> None:
    class RewardEnv(FakeEnv):
        def __init__(self):
            super().__init__()
            self.term = torch.zeros(3)

        def step(self, actions):
            state = super().step(actions)
            self.term.fill_(len(self.actions))
            state.reward_terms["alive"] = self.term
            return state

    env = RewardEnv()
    env.initialize()
    collector = ChunkCollector(env, FakeActor(), FakeCritic(), AppoCfg(rollout_steps=2), torch.device("cpu"))
    chunk, returns, lengths, _, terms = collector.collect()
    assert terms == {"alive": 1.5}
    assert returns == [1.0] * 4  # raw returns not bootstrap reward or reward-term sum
    assert lengths == [1] * 4
    _, _, _, _, next_terms = collector.collect()
    assert next_terms == {"alive": 3.5}
    assert terms == {"alive": 1.5}  # prior report owns the scalar snapshot
