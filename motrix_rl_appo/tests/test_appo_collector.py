# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import os
import threading
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext

import gymnasium as gym
import numpy as np
import pytest
import torch
from motrix_rl_appo.collector import ChunkCollector, CollectorWorker, env_perf_timings, publish_chunk
from motrix_rl_appo.config import AppoCfg, NetworkCfg
from motrix_rl_appo.history import ChunkHistory
from motrix_rl_appo.transport import CollectorConnection, chunk_schema, take_chunk

from motrix_env_core.observations import EnvObs, ObservationGroupSpec, ObservationSpec
from motrix_env_core.perf import Perf
from motrix_env_core.rl.env import ArrayEnvState
from motrix_env_core.rl.metrics import CollectedMetrics, EpisodeMetricBatch, MetricSummary
from motrix_rl.log.timing import TimingScope
from motrix_rl.transport.ring import HostTransitionRing


class FakeActor:
    is_recurrent = False
    memory_size = 0

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return obs * 10, obs[:, 0] * -2, obs * 10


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

    def __init__(self) -> None:
        self.obs = torch.tensor([[1.0], [2.0], [3.0]])
        self.value = self.obs + 10
        self.actions: list[torch.Tensor] = []
        self.reset_calls = 0
        self.metric_totals = torch.zeros(3, dtype=torch.float64)
        self.metric_counts = torch.zeros(3, dtype=torch.int64)

    def reset(self) -> ArrayEnvState:
        self.reset_calls += 1
        self.state = self._make_state(torch.zeros(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool))
        return self.state

    def _make_state(self, terminated: torch.Tensor, truncated: torch.Tensor) -> ArrayEnvState:
        return ArrayEnvState(
            EnvObs({"policy": self.obs, "value": self.value}),
            torch.ones(3),
            terminated,
            truncated,
            torch.zeros(3, dtype=torch.long),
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
        return self._make_state(terminated, truncated)


@pytest.mark.parametrize("ending", ["stop", "publish_stop", "collect_error", "publish_error", "first_error"])
def test_worker_affinity_preserves_real_chunks_and_restores_before_cleanup(monkeypatch, ending: str) -> None:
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

    monkeypatch.setattr(collector_module, "ArrayRLEnv", FakeEnv)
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
    initial = env.reset()
    collector = ChunkCollector(env, FakeActor(), FakeCritic(), AppoCfg(rollout_steps=2), torch.device("cpu"))
    assert env.reset_calls == 1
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
    env.reset()
    collector = ChunkCollector(env, FakeActor(), FakeCritic(), cfg, torch.device(device))
    chunk, returns, lengths, metrics, _ = collector.collect()
    assert metrics == CollectedMetrics(episodes={"test": MetricSummary(2.0, 2)})
    torch.testing.assert_close(chunk["obs"][:, :, 0], torch.tensor([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]))
    torch.testing.assert_close(chunk["critic_obs"], chunk["obs"] + 10)
    torch.testing.assert_close(chunk["actions"], chunk["obs"] * 10)
    torch.testing.assert_close(chunk["behaviour_logp"], -2 * chunk["obs"][:, :, 0])
    # Only lane 2 times out without failure. Use its original critic values (13, 14), not (14, 15).
    torch.testing.assert_close(chunk["rewards"], torch.tensor([[1.0, 1.0], [1.0, 1.0], [7.5, 8.0]]))
    torch.testing.assert_close(chunk["last_critic_obs"][:, 0], torch.tensor([13.0, 14.0, 15.0]))
    assert chunk["dones"].tolist() == [[False, False], [True, True], [True, True]]
    assert returns == [1.0, 1.0, 1.0, 1.0]
    assert lengths == [1, 1, 1, 1]
    assert torch.equal(env.actions[0], chunk["actions"][:, 0])
    # Storage survives further env writes, including endpoint.
    env.obs.add_(100)
    env.value.add_(100)
    assert chunk["last_critic_obs"][0, 0] == 13


@pytest.mark.parametrize(
    ("device", "storage"),
    [
        ("cpu", "cpu"),
        pytest.param("cuda:0", "cpu", marks=pytest.mark.integration),
        pytest.param("cuda:0", "cuda:0", marks=pytest.mark.integration),
    ],
)
def test_gru_chunk_boundary_and_per_lane_reset(device: str, storage: str) -> None:
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    class RecurrentActor:
        is_recurrent = True
        memory_size = 2

        def sample_step(
            self, obs: torch.Tensor, hidden: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            assert obs.device == hidden.device and hidden.dtype == torch.float32
            return hidden[:, :1], -hidden[:, 1], hidden + obs, hidden[:, :1]

    class StaggeredEnv(FakeEnv):
        def step(self, actions: torch.Tensor) -> ArrayEnvState:
            state = super().step(actions)
            state.terminated[:] = torch.tensor([False, len(self.actions) == 1, False])
            state.truncated[:] = torch.tensor([False, False, len(self.actions) == 2])
            return state

    env = StaggeredEnv()
    env.reset()
    cfg = AppoCfg(actor=NetworkCfg(gru_hidden_dim=2), rollout_steps=2)
    collector = ChunkCollector(env, RecurrentActor(), FakeCritic(), cfg, torch.device(device), torch.device(storage))
    first, *_ = collector.collect()
    assert first["initial_hidden"].device == torch.device(storage)
    torch.testing.assert_close(first["initial_hidden"].cpu(), torch.zeros(3, 2))
    torch.testing.assert_close(first["actions"][:, :, 0].cpu(), torch.tensor([[0.0, 1.0], [0.0, 0.0], [0.0, 3.0]]))
    second, *_ = collector.collect()
    torch.testing.assert_close(second["initial_hidden"].cpu(), torch.tensor([[3.0, 3.0], [3.0, 3.0], [0.0, 0.0]]))
    expected = torch.tensor([[3.0, 6.0], [3.0, 7.0], [0.0, 5.0]])
    torch.testing.assert_close(second["actions"][:, :, 0].cpu(), expected)
    torch.testing.assert_close(second["behaviour_logp"].cpu(), -expected)


def test_sparse_timeout_batch_preserves_lane_step_pairs_and_raw_rewards() -> None:
    class SparseEnv(FakeEnv):
        def step(self, actions: torch.Tensor) -> ArrayEnvState:
            state = super().step(actions)
            state.truncated.zero_()
            if len(self.actions) == 1:
                state.truncated[2] = True
            if len(self.actions) == 4:
                state.truncated[:] = True  # Lane 1 is also terminated: no bootstrap.
            return state

    class BatchCritic(FakeCritic):
        def __init__(self) -> None:
            self.batches: list[int] = []

        def __call__(self, obs: torch.Tensor) -> torch.Tensor:
            self.batches.append(len(obs))
            return super().__call__(obs)

    env = SparseEnv()
    env.reset()
    critic = BatchCritic()
    cfg = AppoCfg(rollout_steps=4)
    cfg.algorithm.gamma = 0.5
    collector = ChunkCollector(env, FakeActor(), critic, cfg, torch.device("cpu"))
    chunk, *_ = collector.collect()
    expected = torch.ones(3, 4)
    expected[2, 0] += 0.5 * 13
    expected[0, 3] += 0.5 * 14
    expected[2, 3] += 0.5 * 16
    torch.testing.assert_close(chunk["rewards"], expected)
    torch.testing.assert_close(collector.state.reward, torch.ones(3))
    assert critic.batches == [3]
    second, *_ = collector.collect()
    torch.testing.assert_close(second["rewards"], torch.ones(3, 4))
    assert critic.batches == [3]


def test_chunk_episode_deltas_are_consumed_and_unfinished_returns_cross_chunks() -> None:
    class DelayedEnv(FakeEnv):
        def step(self, actions: torch.Tensor) -> ArrayEnvState:
            self.actions.append(actions.clone())
            self.metric_totals.zero_()
            self.metric_counts.zero_()
            done = torch.full((3,), len(self.actions) == 3, dtype=torch.bool)
            return self._make_state(done, torch.zeros(3, dtype=torch.bool))

    env = DelayedEnv()
    env.reset()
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
    env.reset()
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
    env.reset()
    collector = ChunkCollector(env, FakeActor(), FakeCritic(), AppoCfg(rollout_steps=2), torch.device("cpu"))
    chunk, returns, lengths, _, terms = collector.collect()
    assert terms == {"alive": 1.5}
    assert returns == [1.0] * 4  # raw returns not bootstrap reward or reward-term sum
    assert lengths == [1] * 4
    _, _, _, _, next_terms = collector.collect()
    assert next_terms == {"alive": 3.5}
    assert terms == {"alive": 1.5}  # prior report owns the scalar snapshot


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("APPO_TEST_CUDA") != "1", reason="set APPO_TEST_CUDA=1 for real CUDA")
def test_worker_refreshes_a_recurrent_actor_through_its_staged_snapshot(monkeypatch) -> None:
    """cuDNN owns the GRU weight layout, so a recurrent actor is refreshed by copy, not by rebinding."""
    from motrix_rl_appo import collector as collector_module

    stop = threading.Event()
    env = FakeEnv()
    env.perf = Perf()
    cfg = AppoCfg(
        actor=NetworkCfg(hidden_dims=[4], gru_hidden_dim=4), critic=NetworkCfg(hidden_dims=[4]), rollout_steps=1
    )
    connection = CollectorConnection(
        HostTransitionRing(chunk_schema(1, 1, 1, 1, memory_size=4), 2, env.num_envs), None, []
    )
    seen: dict[str, object] = {"collects": 0}

    class EnvSpec:
        def make(self, *, num_envs: int, seed: int) -> FakeEnv:
            return env

    class RuntimeContext:
        @contextmanager
        def cpu_affinity(self) -> Iterator[None]:
            yield

    class Startup:
        def send(self, dims) -> None:
            pass

        def poll(self, timeout: float) -> bool:
            return True

        def recv(self) -> CollectorConnection:
            return connection

        def close(self) -> None:
            pass

    class Metrics:
        def put(self, report) -> None:
            if seen["collects"] == 2:
                stop.set()

        def cancel_join_thread(self) -> None:
            pass

        def close(self) -> None:
            pass

    class Receiver:
        loaded_version = 1
        version = 2

        def maybe_load(self, modules, norms, flat) -> None:
            seen["actor"] = modules["actor"]
            if self.loaded_version == 1:
                # A newly published learner version lands in the staged snapshots.
                flat["actor"].fill_(0.05)
                flat["critic"].fill_(0.02)
                self.loaded_version = 2

    collect = ChunkCollector.collect

    def tracked_collect(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            chunk = collect(self)
        assert not [str(w.message) for w in caught if "contiguous chunk" in str(w.message)]
        assert all(torch.all(parameter == 0.05) for parameter in seen["actor"].parameters())
        assert all(torch.all(parameter == 0.02) for parameter in self.critic.parameters())
        seen["collects"] += 1
        return chunk

    monkeypatch.setattr(collector_module, "ArrayRLEnv", FakeEnv)
    monkeypatch.setattr(collector_module, "weight_receiver_for", lambda *args: Receiver())
    monkeypatch.setattr(ChunkCollector, "collect", tracked_collect)
    worker = CollectorWorker(EnvSpec(), env.num_envs, 1, cfg, "cuda:0", stop, Startup(), Metrics())

    worker.run(RuntimeContext())

    assert seen["collects"] == 2


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("APPO_TEST_CUDA") != "1", reason="set APPO_TEST_CUDA=1 for real CUDA")
def test_cuda_recurrent_chunks_replay_from_their_boundary_memory() -> None:
    """What the collector records on CUDA is what the learner replays, chunk after chunk."""
    from motrix_rl_appo.config import AlgorithmCfg
    from motrix_rl_appo.learner import APPOLearner
    from motrix_rl_appo.networks import build_actor, build_critic

    device = torch.device("cuda:0")
    cfg = AppoCfg(
        actor=NetworkCfg(hidden_dims=[8], gru_hidden_dim=4),
        critic=NetworkCfg(hidden_dims=[8]),
        algorithm=AlgorithmCfg(num_learning_epochs=2, num_mini_batches=1),
        rollout_steps=3,
    )
    actor = build_actor(cfg.actor, 1, 1).to(device).eval()
    critic = build_critic(cfg.critic, 1).to(device).eval()
    env = FakeEnv()
    env.reset()
    collector = ChunkCollector(env, actor, critic, cfg, device, torch.device("cpu"))
    ring = HostTransitionRing(chunk_schema(3, 1, 1, 1, memory_size=4), 2, env.num_envs)
    learner = APPOLearner(cfg, 1, 1, 1, device)
    for module, source in ((learner.actor, actor), (learner.critic, critic), (learner.target_actor, actor)):
        module.load_state_dict(source.state_dict())

    for _ in range(2):
        chunk, *_ = collector.collect()
        live_hidden = collector._hidden.clone()
        # Compare at zero lag: both learner snapshots are the policy that sampled the chunk.
        for module in (learner.actor, learner.target_actor):
            module.load_state_dict(actor.state_dict())
        assert publish_chunk(ring, chunk, threading.Event(), 5.0)
        batch = take_chunk(ring, device, ChunkHistory())
        assert batch["initial_hidden"].shape == (env.num_envs, 4)
        assert batch["dones"].shape == (3, env.num_envs)
        with torch.no_grad():
            # Replaying from the shipped boundary memory reproduces the collector's live memory.
            hidden = batch["initial_hidden"].clone()
            for step in range(3):
                if step:
                    hidden[batch["dones"][step - 1]] = 0.0
                _, hidden = actor.mean_step(batch["obs"][step], hidden)
            # The collector also clears lanes whose episode ends on the last recorded step.
            hidden[batch["dones"][-1]] = 0.0
            torch.testing.assert_close(hidden, live_hidden, atol=0, rtol=0)
        prepared = learner.process(batch)
        # cuDNN may run single-step sampling and padded sequence replay through
        # different kernels; with TF32 the resulting log-probabilities can differ by ~1e-3.
        torch.testing.assert_close(prepared.target_logp, batch["behaviour_logp"], atol=2e-3, rtol=0)
        assert all(torch.isfinite(torch.tensor(value)) for value in learner.update(batch).values())
    assert all(action.shape == (env.num_envs, 1) for action in env.actions)


@pytest.mark.parametrize("memory", [0, 8])
def test_mean_action_metrics_reuse_sample_and_preserve_rng(memory: int) -> None:
    from motrix_rl_appo.networks import build_actor

    cfg = AppoCfg(actor=NetworkCfg(hidden_dims=[8], gru_hidden_dim=memory), rollout_steps=3)
    actor = build_actor(cfg.actor, 1, 1).eval()
    outputs = []
    for enabled in (False, True):
        cfg.log_mean_action_metrics = enabled
        env = FakeEnv()
        env.reset()
        collector = ChunkCollector(env, actor, FakeCritic(), cfg, torch.device("cpu"))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            chunk, _, _, metrics, _ = collector.collect()
            first = {name: value.clone() for name, value in chunk.items()}
            second, *_ = collector.collect()
            outputs.append((first, second, torch.random.get_rng_state()))
        if not enabled:
            assert "mean_action_delta_rms" not in metrics.episodes
            continue
        # Both ending lanes reset each step: previous mean and delta are zero.
        obs = first["obs"][1:].reshape(-1, 1)
        with torch.no_grad():
            means = actor.mean_step(obs, torch.zeros(len(obs), memory))[0] if memory else actor.mean(obs)
        for key in ("mean_action_delta_rms", "mean_action_jerk_rms"):
            assert metrics.episodes[key].count == len(obs)
            assert metrics.episodes[key].total == pytest.approx(means.abs().sum().item(), abs=1e-6)
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


def test_mean_action_episode_history_survives_drain() -> None:
    from motrix_rl_appo.mean_action_metrics import MeanActionMetrics

    metrics = MeanActionMetrics(2, 1, torch.device("cpu"))
    metrics.record(torch.tensor([[1.0], [3.0]]), torch.tensor([False, True]))
    assert metrics.drain().episodes["mean_action_delta_rms"] == MetricSummary(3.0, 1)
    assert not metrics.drain().episodes
    metrics.record(torch.tensor([[4.0], [2.0]]), torch.tensor([True, True]))
    values = metrics.drain().episodes
    assert values["mean_action_delta_rms"] == MetricSummary(4.0, 2)
    assert values["mean_action_jerk_rms"] == MetricSummary(3.5, 2)


def test_mean_action_metrics_reduce_over_actions_before_time() -> None:
    from motrix_rl_appo.mean_action_metrics import MeanActionMetrics

    metrics = MeanActionMetrics(1, 2, torch.device("cpu"))
    # Consecutive deltas [3, 4] and [0, 0] have RMS 5/sqrt(2) and 0.
    mean = torch.tensor([[3.0, 4.0]])
    metrics.record(mean, torch.tensor([False]))
    metrics.record(mean, torch.tensor([True]))
    mean.zero_()
    result = metrics.drain().episodes
    assert result["mean_action_delta_rms"].total == pytest.approx(2.5 / 2**0.5)
    assert result["mean_action_jerk_rms"].total == pytest.approx(5 / 2**0.5)
