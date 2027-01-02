# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

"""Multi-collector topology unit tests: control aggregation, env sharding,
strict-UTD accounting across sharded slots, stats aggregation and NUMA
helper selection. Process-level behavior is covered by end-to-end training."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from fastsac_async_mocks import make_mock_learner
from motrix_rl_builtin.fastsac.async_impl.learner import Learner
from motrix_rl_builtin.fastsac.async_impl.stats import aggregate_collector_stats
from motrix_rl_builtin.fastsac.async_impl.transport import Control, HostTransitionRing, fastsac_transition_schema

from motrix_env_core.rl.metrics import CollectedMetrics, MetricSummary
from motrix_rl.log.collector_stats import CollectorStats
from motrix_rl.log.metric_buffer import env_metric_values
from motrix_rl.log.timing import TimingReport, TimingScope


def test_control_aggregates_per_collector_steps() -> None:
    control = Control(num_collectors=3)
    control.inc_collector_steps(0)
    control.inc_collector_steps(1)
    control.inc_collector_steps(1)
    control.inc_collector_steps(2)

    assert control.collector_steps == 4
    assert control.collector_steps_at(0) == 1
    assert control.collector_steps_at(1) == 2
    assert control.collector_steps_at(2) == 1


def test_control_resume_restarts_each_collector_from_checkpointed_iteration() -> None:
    control = Control(num_collectors=2)
    control.resume_collector_steps(5)

    # v is in full-batch equivalents: each collector's own counter restarts at v
    assert (control.collector_steps_at(0), control.collector_steps_at(1)) == (5, 5)
    assert control.collector_steps == 10


def test_single_collector_control_matches_previous_single_counter() -> None:
    control = Control()
    control.resume_collector_steps(7)
    control.inc_collector_steps(0)

    assert control.collector_steps == 8


def _strict_learner(num_updates: int) -> Learner:
    learner = Learner.__new__(Learner)
    learner.agent = SimpleNamespace(cfg=SimpleNamespace(num_updates=num_updates))
    learner.async_options = SimpleNamespace(utd_mode="strict")
    learner.control = SimpleNamespace(collector_steps=0, num_collectors=1)
    return learner


def _push_batch(ring, tag: float) -> None:
    n = ring.num_envs
    obs = torch.full((n, ring.data["obs"].shape[-1]), tag)
    actions = torch.zeros(n, ring.data["actions"].shape[-1])
    rewards = torch.zeros(n)
    dones = torch.zeros(n, dtype=torch.long)
    pushed = ring.push(
        {
            "obs": obs,
            "critic_obs": obs,
            "actions": actions,
            "rewards": rewards,
            "dones": dones,
            "truncations": dones,
        }
    )
    assert pushed


def test_drain_merges_shard_generations_into_full_batches() -> None:
    rings = [HostTransitionRing(fastsac_transition_schema(3, 3, 2), 4, 4) for _ in range(2)]
    extends: list = []
    learner = make_mock_learner(rings, extends)

    # only collector 0 produced generation 0: nothing is ingestible yet
    _push_batch(rings[0], 1.0)
    assert learner.drain() == 0
    assert extends == []

    # collector 1 catches up: generation 0 merges into one full 8-env batch
    _push_batch(rings[1], 2.0)
    assert learner.drain() == 1
    assert len(extends) == 1
    merged_obs = extends[0][0]
    # batched runs are slot-major: (count, num_envs, dim)
    assert merged_obs.shape == (1, 8, 3)
    # env blocks concatenate in collector order
    assert merged_obs[0, :4].eq(1.0).all()
    assert merged_obs[0, 4:].eq(2.0).all()
    # both read cursors advanced past the consumed generation
    assert all(ring.read_completed_count == 1 for ring in rings)


def test_drain_holds_generation_until_all_rings_deliver() -> None:
    rings = [HostTransitionRing(fastsac_transition_schema(3, 3, 2), 4, 4) for _ in range(2)]
    extends: list = []
    learner = make_mock_learner(rings, extends)

    _push_batch(rings[0], 1.0)
    _push_batch(rings[0], 1.5)
    _push_batch(rings[1], 2.0)
    assert learner.drain() == 1
    # generation 1 waits for collector 1's second slot
    assert learner._pending.next_gen == 1
    _push_batch(rings[1], 2.5)
    assert learner.drain() == 1
    assert all(ring.read_completed_count == 2 for ring in rings)


def test_single_ring_drain_batches_multiple_slots() -> None:
    ring = HostTransitionRing(fastsac_transition_schema(3, 3, 2), 4, 4)
    extends: list = []
    learner = make_mock_learner([ring], extends)

    for tag in (1.0, 2.0, 3.0):
        _push_batch(ring, tag)
    assert learner.drain() == 3
    # one extend_batch with all three batches stacked along the slot axis
    assert len(extends) == 1
    assert extends[0][0].shape == (3, 4, 3)
    assert extends[0][0][0].eq(1.0).all()
    assert extends[0][0][2].eq(3.0).all()
    assert ring.read_completed_count == 3


def _snapshot(collector_id: int, ret: float, episodes: int, lag: int, collect_ms: float) -> CollectorStats:
    return CollectorStats(
        collector_id=collector_id,
        mean_return=ret,
        mean_episode_length=100.0,
        episodes=episodes,
        reward_terms={"alive": 0.5},
        env_metrics=CollectedMetrics(),
        diagnostics={"policy_lag": lag},
        timings=TimingReport((TimingScope("collector", collect_ms / 1000.0, 1),)),
    )


def test_aggregate_collector_stats_merges_snapshots() -> None:
    per_collector = {0: _snapshot(0, 10.0, 4, 1, 8.0), 1: _snapshot(1, 20.0, 6, 3, 12.0)}
    stats = aggregate_collector_stats(per_collector)

    assert stats.mean_return == pytest.approx(15.0)
    assert stats.policy_lag == 3


def test_episode_metrics_merge_additive_summaries_across_collectors() -> None:
    snapshots = {
        index: replace(
            _snapshot(index, 10.0, 4, 1, 8.0),
            env_metrics=CollectedMetrics(
                gauges={"step/height": float(index + 1), "episode/user/count": float(index + 5)},
                episodes={"score": MetricSummary(total, count), "user/sum": MetricSummary(total, count)},
            ),
        )
        for index, (total, count) in enumerate(((6.0, 2), (20.0, 1)))
    }
    metrics = aggregate_collector_stats(snapshots).env_metrics
    assert metrics.gauges == {"step/height": 1.5, "episode/user/count": 5.5}
    assert metrics.episodes == {"score": MetricSummary(26.0, 3), "user/sum": MetricSummary(26.0, 3)}


def test_pending_episode_metrics_survive_queue_drain_and_wait_for_readiness() -> None:
    from queue import Queue

    from motrix_rl_builtin.fastsac.async_impl.stats import AsyncTrainingStatsAggregator, AsyncTrainingStatsSource

    queues = [Queue(), Queue()]
    source = AsyncTrainingStatsSource(
        collector_data_queues=queues,
        learner_data_queue=Queue(),
        control=SimpleNamespace(collector_steps=4),
        num_envs=4,
        num_collectors=2,
        num_learners=0,
        num_iterations=10,
        resume_step=0,
        per_collector_stats={0: None, 1: None},
        learner_payloads={},
    )
    aggregator = AsyncTrainingStatsAggregator(learning_starts=0)

    def report(index, total, count, height):
        return replace(
            _snapshot(index, 10.0, 4, 1, 8.0),
            env_metrics=CollectedMetrics(
                gauges={"step/height": height},
                episodes={"score": MetricSummary(total, count)},
            ),
        )

    queues[0].put(report(0, 6.0, 2.0, 1.0))
    assert aggregator.collect(source) is None
    queues[0].put(report(0, 12.0, 1.0, 3.0))
    queues[1].put(report(1, 20.0, 1.0, 5.0))
    first = aggregator.collect(source)
    assert first.env_metrics.gauges["env/step/height"] == 4.0  # Latest gauge per collector.
    assert first.env_metrics.episodes == {"score": MetricSummary(38.0, 4)}

    # Cached snapshots remain available for gauges, never replay episode deltas.
    empty = aggregator.collect(source)
    assert empty.env_metrics.gauges["env/step/height"] == 4.0
    assert empty.env_metrics.episodes == {}
    queues[1].put(report(1, 8.0, 2.0, 7.0))
    next_window = aggregator.collect(source)
    assert next_window.env_metrics.episodes == {"score": MetricSummary(8.0, 2)}


@pytest.mark.parametrize("learner_payload", [None, {"rank": 0, "training_started": False}])
def test_finish_delivers_warmup_increments_and_notices_once_without_ready_learner(learner_payload) -> None:
    from queue import Queue

    from motrix_rl_builtin.fastsac.async_impl.stats import AsyncTrainingStatsAggregator, AsyncTrainingStatsSource

    collectors, learners = Queue(), Queue()
    source = AsyncTrainingStatsSource(
        collector_data_queues=[collectors],
        learner_data_queue=learners,
        control=SimpleNamespace(collector_steps=12),
        num_envs=2,
        num_collectors=1,
        num_learners=1,
        num_iterations=100,
        resume_step=0,
        per_collector_stats={0: None},
        learner_payloads={0: learner_payload},
    )
    collectors.put(
        replace(_snapshot(0, 7.0, 1, 1, 8.0), env_metrics=CollectedMetrics(episodes={"tail": MetricSummary(7.0, 1)}))
    )
    notice = {"step": 12, "path": "checkpoint.pt"}
    learners.put({"rank": 0, "checkpoint_saved": notice})
    aggregator = AsyncTrainingStatsAggregator(learning_starts=100)
    assert aggregator.collect(source) is None
    first = aggregator.finish(source)
    assert first.scalars == {}
    assert first.env_metrics.episodes == {"tail": MetricSummary(7.0, 1)}
    assert first.checkpoint_notices == (notice,)
    second = aggregator.finish(source)
    assert second.env_metrics.episodes == {}
    assert second.checkpoint_notices == ()
    assert second.timings.roots == ()


def test_worker_timing_reports_are_accumulated_once_without_reusing_cached_snapshots() -> None:
    from queue import Queue

    from motrix_rl_builtin.fastsac.async_impl.stats import AsyncTrainingStatsAggregator, AsyncTrainingStatsSource

    queues = [Queue(), Queue()]
    for duration in (8.0, 12.0):
        queues[0].put(_snapshot(0, 10.0, 4, 1, duration))
    queues[1].put(_snapshot(1, 20.0, 6, 3, 20.0))
    source = AsyncTrainingStatsSource(
        collector_data_queues=queues,
        learner_data_queue=Queue(),
        control=SimpleNamespace(collector_steps=4),
        num_envs=4,
        num_collectors=2,
        num_learners=0,
        num_iterations=10,
        resume_step=0,
        per_collector_stats={0: None, 1: None},
        learner_payloads={},
    )
    aggregator = AsyncTrainingStatsAggregator(learning_starts=0)
    first = aggregator.collect(source)
    assert first.timings == TimingReport(
        (
            TimingScope("collector[0]", 0.020, 2),
            TimingScope("collector[1]", 0.020, 1),
        )
    )
    assert aggregator.collect(source).timings == TimingReport()
    queues[1].put(_snapshot(1, 20.0, 6, 3, 30.0))
    assert aggregator.collect(source).timings == TimingReport((TimingScope("collector[1]", 0.030, 1),))


def test_aggregate_collector_stats_skips_missing_collectors() -> None:
    stats = aggregate_collector_stats({0: _snapshot(0, 10.0, 4, 1, 8.0), 1: None})

    assert stats.mean_return == pytest.approx(10.0)


def test_aggregate_collector_stats_defaults_without_snapshots() -> None:
    stats = aggregate_collector_stats({0: None, 1: None})

    assert stats.mean_return is None
    assert stats.policy_lag == 0


def test_extend_batch_matches_repeated_extend_including_wraparound() -> None:
    """extend_batch writes exactly what successive extend calls would, including
    a run that wraps the circular buffer end — n-step time adjacency depends on it."""
    from motrix_rl_builtin.fastsac.buffer import SimpleReplayBuffer

    def make():
        return SimpleReplayBuffer(n_env=4, buffer_size=5, n_obs=3, n_act=2, n_critic_obs=3, device="cpu")

    def batch(tag: float, count: int):
        obs = torch.stack([torch.full((4, 3), tag) for _ in range(count)], dim=0)
        actions = torch.zeros(count, 4, 2)
        rewards = torch.tensor([[float(tag + j)] * 4 for j in range(count)])
        flags = torch.zeros(count, 4, dtype=torch.long)
        return obs, obs.clone(), actions, rewards, flags, flags.clone()

    stepwise, batched = make(), make()
    tags = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]  # runs past buffer_size -> wraps
    i = 0
    while i < len(tags):
        count = 2 if i + 1 < len(tags) else 1
        b = batch(0.0, count)  # obs tag overwritten per column below
        obs = torch.stack([torch.full((4, 3), tags[i + j]) for j in range(count)], dim=0)
        rewards = torch.tensor([[float(i + j)] * 4 for j in range(count)])
        batched.extend_batch(obs, obs.clone(), b[2], rewards, b[4], b[5])
        for j in range(count):
            single = batch(tags[i + j], 1)
            single = (single[0], single[1], single[2], torch.full((4, 1), float(i + j)), single[4], single[5])
            stepwise.extend(*(f[:, 0] for f in single))
        i += count

    for name in ("observations", "actions", "rewards", "dones"):
        torch.testing.assert_close(getattr(stepwise, name), getattr(batched, name))
    assert batched.ptr == stepwise.ptr
    assert batched.num_stored == 5


def _lockstep_learner(num_updates: int, utd_mode: str, last_gstep: int = 5) -> tuple[Learner, list]:
    learner = Learner.__new__(Learner)
    learner.agent = SimpleNamespace(
        cfg=SimpleNamespace(num_updates=num_updates),
        rb=SimpleNamespace(num_stored=1),
        device=torch.device("cpu"),
    )
    learner.async_options = SimpleNamespace(utd_mode=utd_mode, idle_sleep_s=0.0)
    learner.control = SimpleNamespace(collector_steps=100, num_collectors=2, stop=False)
    learner.ddp_rank = 0
    learner._learning_starts = 10
    learner._staging = None
    learner._last_train_gstep = last_gstep
    learner._last_train_timing = TimingReport()
    learner.weights = []
    learner.agent.rb.num_stored = 10
    calls: list = []

    def update(n):
        calls.append(n)
        learner.agent._last_update_timing = TimingScope(
            "compute", n * 0.001, 1, (TimingScope("critic", n * 0.0005, n),)
        )

    learner.agent.update = update
    learner.publish_if_due = lambda: True
    return learner, calls


def test_lockstep_strict_due_scales_with_global_step_delta(monkeypatch) -> None:
    import torch.distributed as dist

    monkeypatch.setattr(dist, "broadcast", lambda tensor, src=0: tensor)
    learner, calls = _lockstep_learner(num_updates=4, utd_mode="strict")

    assert learner.maybe_train(8)  # delta 3
    assert sum(calls) == 12 and all(c == 4 for c in calls)
    assert not learner.maybe_train(8)  # no new global batches -> no update
    assert sum(calls) == 12
    assert learner.maybe_train(9)
    assert sum(calls) == 16


def test_lockstep_learner_bound_runs_base_on_any_progress(monkeypatch) -> None:
    import torch.distributed as dist

    monkeypatch.setattr(dist, "broadcast", lambda tensor, src=0: tensor)
    learner, calls = _lockstep_learner(num_updates=4, utd_mode="learner_bound")

    assert learner.maybe_train(6)
    assert sum(calls) == 4
    assert not learner.maybe_train(6)
    assert sum(calls) == 4


def test_lockstep_gated_before_learning_starts(monkeypatch) -> None:
    import torch.distributed as dist

    monkeypatch.setattr(dist, "broadcast", lambda tensor, src=0: tensor)
    learner, calls = _lockstep_learner(num_updates=4, utd_mode="strict")
    learner.control.collector_steps = 19  # < learning_starts(10) * num_collectors(2)

    assert not learner.maybe_train(8)
    assert calls == []


def test_normalizer_stat_sync_merges_shards(monkeypatch) -> None:
    """_sync_normalizer_stats merges per-rank (n, Sum, SumSq) into global stats."""
    import torch.distributed as dist
    from motrix_rl_builtin.fastsac.buffer import EmpiricalNormalization

    def make_norm(seed: int, data: torch.Tensor) -> EmpiricalNormalization:
        norm = EmpiricalNormalization(data.shape[1:], torch.device("cpu"))
        torch.manual_seed(seed)
        norm.update(data)
        return norm

    a = make_norm(0, torch.randn(1000, 5) * 2.0 + 1.0)
    b = make_norm(1, torch.randn(300, 5) * 0.5 - 2.0)

    # the other rank's flat sufficient statistics (seeded from its publics)
    b.seed_local_accumulators()
    other = b.local_sufficient_stats_flat()

    def fake_all_reduce(flat, op=None):  # noqa: ARG001
        flat += other

    a_count, a_mean, a_var = a.count.item(), a._mean.clone(), a._var.clone()

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    learner = Learner.__new__(Learner)
    learner.agent = SimpleNamespace(world_size=2, obs_normalizer=a, critic_obs_normalizer=None)
    learner._sync_normalizer_stats()

    # global empirical stats over both shards (Chan merge of sufficient stats)
    n = a_count + b.count.item()
    global_mean = (a_count * a_mean.squeeze(0) + b.count * b._mean.squeeze(0)) / n
    torch.testing.assert_close(a._mean.squeeze(0), global_mean)
    global_var = (
        a_count * a_var.squeeze(0)
        + b.count * b._var.squeeze(0)
        + a_count * b.count / n * (a_mean.squeeze(0) - b._mean.squeeze(0)) ** 2
    ) / n
    torch.testing.assert_close(a._var.squeeze(0), global_var)
    assert a.count == n


def test_normalizer_stat_sync_zero_count_is_noop(monkeypatch) -> None:
    """A never-updated normalizer (count=0) must contribute zeros, not NaN."""
    import torch.distributed as dist
    from motrix_rl_builtin.fastsac.buffer import EmpiricalNormalization

    fresh = EmpiricalNormalization(5, torch.device("cpu"))  # count=0
    other = EmpiricalNormalization(5, torch.device("cpu"))
    other.update(torch.randn(300, 5))

    other.seed_local_accumulators()
    other_flat = other.local_sufficient_stats_flat()
    monkeypatch.setattr(dist, "all_reduce", lambda flat, op=None: flat.__iadd__(other_flat))
    learner = Learner.__new__(Learner)
    learner.agent = SimpleNamespace(world_size=2, obs_normalizer=fresh, critic_obs_normalizer=None)
    learner._sync_normalizer_stats()

    assert torch.isfinite(fresh._mean).all() and torch.isfinite(fresh._std).all()
    torch.testing.assert_close(fresh._mean.squeeze(0), other._mean.squeeze(0))
    torch.testing.assert_close(fresh._var.squeeze(0), other._var.squeeze(0))
    assert fresh.count == 300


def test_strict_catchup_preserves_every_update_and_publication_timing(monkeypatch) -> None:
    import torch.distributed as dist
    from motrix_rl_builtin.fastsac.async_impl import learner as learner_module

    monkeypatch.setattr(dist, "broadcast", lambda tensor, src=0: tensor)
    ticks = iter(i * 0.001 for i in range(32))
    monkeypatch.setattr(learner_module, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    learner, calls = _lockstep_learner(num_updates=4, utd_mode="strict", last_gstep=5)
    assert learner.maybe_train(8)
    assert calls == [4, 4, 4]
    schedule, update, publication = learner._last_train_timing.roots
    assert schedule.calls == 1
    assert update.total_s == pytest.approx(0.003)
    assert update.calls == 3
    assert update.children[0].calls == 12
    assert publication.total_s == pytest.approx(0.003)
    assert publication.calls == 3


def test_warmup_decision_reports_schedule_without_training(monkeypatch) -> None:
    from motrix_rl_builtin.fastsac.async_impl import learner as learner_module

    ticks = iter((1.0, 1.25))
    monkeypatch.setattr(learner_module, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    learner, calls = _lockstep_learner(num_updates=4, utd_mode="strict")
    learner.ddp_rank = None
    learner.control.collector_steps = 0
    learner._last_train_timing = TimingReport((TimingScope("update", 9.0, 1),))
    assert not learner.maybe_train(8)
    assert calls == []
    assert learner._last_train_timing == TimingReport((TimingScope("schedule", 0.25, 1),))


def test_ddp_readiness_wait_keeps_nested_ingest_and_schedule_even_without_update(monkeypatch) -> None:
    import torch.distributed as dist
    from motrix_rl_builtin.fastsac.async_impl import learner as learner_module

    now = [0.0]

    def broadcast(tensor, src=0):
        now[0] += 0.2

    monkeypatch.setattr(dist, "broadcast", broadcast)
    monkeypatch.setattr(
        learner_module,
        "time",
        SimpleNamespace(
            perf_counter=lambda: now[0],
            sleep=lambda _: now.__setitem__(0, now[0] + 0.3),
        ),
    )
    learner, calls = _lockstep_learner(num_updates=4, utd_mode="strict")
    learner.control.collector_steps = 0
    learner.agent.rb.num_stored = 0

    def drain():
        now[0] += 0.1
        learner.agent.rb.num_stored = 1
        return 1

    learner.drain = drain
    assert not learner.maybe_train(8)
    assert calls == []
    schedule, wait = learner._last_train_timing.roots
    assert schedule == TimingScope("schedule", 0.2, 1)
    assert wait.total_s == pytest.approx(0.4) and wait.calls == 1
    assert wait.children[0].name == "drain" and wait.children[0].calls == 1
    assert wait.children[0].total_s == pytest.approx(0.1)


def test_weight_publication_counts_only_actual_publish(monkeypatch) -> None:
    import torch.distributed as dist

    monkeypatch.setattr(dist, "broadcast", lambda tensor, src=0: tensor)
    learner, _ = _lockstep_learner(num_updates=4, utd_mode="strict")
    learner.publish_if_due = lambda: False
    assert learner.maybe_train(8)
    assert [scope.name for scope in learner._last_train_timing.roots] == ["schedule", "update"]


def test_staging_dependency_is_measured_outside_update(monkeypatch) -> None:
    from motrix_rl_builtin.fastsac.async_impl import learner as learner_module

    now = [0.0]
    monkeypatch.setattr(learner_module, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    learner, _ = _lockstep_learner(num_updates=4, utd_mode="learner_bound")
    learner.ddp_rank = None
    learner._staging = SimpleNamespace(wait=lambda: now.__setitem__(0, now[0] + 0.25))
    learner.publish_if_due = lambda: False
    assert learner.maybe_train(6)
    scopes = {scope.name: scope for scope in learner._last_train_timing.roots}
    assert scopes["data_wait"] == TimingScope("data_wait", 0.25, 1)
    assert scopes["update"].total_s == 0.0


def test_publish_if_due_reports_only_actual_publication() -> None:
    learner = Learner.__new__(Learner)
    learner.agent = SimpleNamespace(update_idx=3)
    learner.async_options = SimpleNamespace(weight_publish_interval=2)
    publications = []
    learner.publish_weights = lambda: publications.append(learner.agent.update_idx)
    assert learner.publish_if_due() is False
    learner.agent.update_idx = 4
    assert learner.publish_if_due() is True
    assert publications == [4]


@pytest.mark.parametrize("name", ["score", "score/count", "score/sum"])
def test_replaced_collector_reports_preserve_episode_deltas_through_multiple_flushes(tmp_path, monkeypatch, name):
    from queue import Queue

    from motrix_rl_builtin.fastsac.async_impl.stats import AsyncTrainingStatsAggregator, AsyncTrainingStatsSource
    from motrix_rl_builtin.fastsac.async_impl.worker import publish_collector_stats

    from motrix_rl.log.training_logger import TrainingLogger

    reports = Queue()
    source = AsyncTrainingStatsSource(
        collector_data_queues=[reports],
        learner_data_queue=Queue(),
        control=SimpleNamespace(collector_steps=1),
        num_envs=2,
        num_collectors=1,
        num_learners=0,
        num_iterations=10,
        resume_step=0,
        per_collector_stats={0: None},
        learner_payloads={},
    )
    aggregator = AsyncTrainingStatsAggregator(learning_starts=0)
    from motrix_rl.log.live import MotrixLiveLogger

    logger = TrainingLogger(tmp_path, MotrixLiveLogger.disabled(), interval=1)
    emitted = []
    monkeypatch.setattr(logger, "_emit", lambda values: emitted.append(dict(values)))

    def publish(total, count, height):
        publish_collector_stats(
            reports,
            replace(
                _snapshot(0, 10.0, 1, 0, 1.0),
                env_metrics=CollectedMetrics(gauges={"height": height}, episodes={name: MetricSummary(total, count)}),
            ),
        )

    try:
        # Two publications before a read replace gauges but must retain both deltas.
        publish(6.0, 2, 1.0)
        publish(20.0, 1, 3.0)
        assert reports.qsize() == 1
        sample = aggregator.collect(source)
        assert sample.env_metrics.gauges == {"env/height": 3.0}
        assert sample.env_metrics.episodes == {name: MetricSummary(26.0, 3)}
        logger.record(env_metric_values(sample.env_metrics))
        logger.advance(env_steps=2)
        logger.flush()
        first = emitted[-1]
        assert first[f"env/episode/{name}"] == pytest.approx(26.0 / 3.0)

        # Cached collector snapshots are not episode events.
        logger.record(env_metric_values(aggregator.collect(source).env_metrics))
        logger.advance(env_steps=2)
        logger.flush()
        assert f"env/episode/{name}" not in emitted[-1]
        publish(12.0, 2, 5.0)
        logger.record(env_metric_values(aggregator.collect(source).env_metrics))
        logger.advance(env_steps=2)
        logger.flush()
        assert emitted[-1][f"env/episode/{name}"] == 6.0
    finally:
        logger.close()
