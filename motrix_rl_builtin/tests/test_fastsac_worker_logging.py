# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import itertools
import queue
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from motrix_rl_builtin.fastsac.async_impl import worker

from motrix_env_core.rl.metrics import EpisodeMetricBatch, MetricSummary
from motrix_rl.cpu_scheduling import CpuPlacement, CpuSchedulingSession
from motrix_rl.log.collector_metrics import CollectorMetrics
from motrix_rl.log.collector_stats import CollectorStats
from motrix_rl.log.timing import TimingReport, TimingScope
from motrix_rl.worker import WorkerContext


@pytest.mark.parametrize("resume_step", [0, 10])
@pytest.mark.parametrize("update_total", [2.0, None])
def test_learner_reports_initial_and_first_update_without_shifting_aligned_windows(
    tmp_path, monkeypatch, resume_step, update_total
):
    control = SimpleNamespace(collector_steps=resume_step, stop=False)
    control.set_stop = lambda: setattr(control, "stop", True)
    agent = SimpleNamespace(
        cfg=SimpleNamespace(learning_starts=0),
        rb=SimpleNamespace(num_stored=1, buffer_size=8),
        num_envs=1,
        window_metrics=SimpleNamespace(stats_and_reset=lambda: {"loss": 1.0}),
        state_dict=lambda: {},
        _last_update_timing=TimingScope("compute", 0.0, 0),
    )
    observed_steps = []

    class Learner:
        def __init__(self, agent, cfg, endpoints, control, ddp_rank):
            self.agent = agent
            self.update_idx = 0
            self._last_train_timing = TimingReport()

        def publish_weights(self):
            pass

        def drain(self):
            control.collector_steps += 1
            return int(control.collector_steps % 2 == 0)

        def maybe_train(self, step):
            if step < resume_step + 2:
                self._last_train_timing = TimingReport((TimingScope("schedule", 0.001, 1),))
                return False
            self.update_idx += 1
            children = (TimingScope("actor", 0.008, 1),) if step % 2 == 0 else ()
            self._last_train_timing = TimingReport(
                (
                    TimingScope("schedule", 0.001, 1),
                    TimingScope("update", (update_total or 0) / 1000, 1, children),
                    TimingScope("weight_publish", 0.003, 1),
                )
            )
            return True

        def wait_ingest(self):
            pass

    class PayloadQueue(queue.Queue):
        def put_nowait(self, payload):
            # Progress increments during drain; the payload describes the loop's input step.
            observed_steps.append(control.collector_steps - 1)
            super().put_nowait(payload)

    monkeypatch.setattr(worker, "Learner", Learner)
    monkeypatch.setattr(worker, "build_agent", lambda *args, **kwargs: agent)
    monkeypatch.setattr(worker, "_install_graceful_sigint", lambda control: None)
    ticks = itertools.count()
    monkeypatch.setattr(
        worker,
        "time",
        SimpleNamespace(
            perf_counter=lambda: next(ticks) / 1000, monotonic=lambda: next(ticks) / 1000, sleep=lambda _: None
        ),
    )
    monkeypatch.setattr(torch, "save", lambda *args: None)
    monkeypatch.setattr(worker.checkpoints, "record_checkpoint_artifact", lambda *args, **kwargs: None)
    handshake = SimpleNamespace(report_ready=lambda *args: None, wait_for_start=lambda control: None)
    payloads = PayloadQueue()
    ring = Mock()
    ring.size.return_value = 0
    worker.LearnerWorker(
        cfg=SimpleNamespace(
            device="cpu", trainer=SimpleNamespace(async_options=SimpleNamespace(learner_cpu_cores=None, idle_sleep_s=0))
        ),
        num_envs=1,
        dims=(1, 1, 1),
        action_scale=torch.ones(1),
        action_bias=torch.zeros(1),
        rings=[],
        weights=[],
        control=control,
        num_iterations=resume_step + 7,
        logging_interval=5,
        save_interval=0,
        run_dir=str(tmp_path),
        checkpoint_dir=str(tmp_path),
        checkpoint_format="pt",
        resume_from=None,
        learner_device=torch.device("cpu"),
        handshake=handshake,
        all_rings=[ring],
        weight_ipc=[],
        collector_ids=[],
        learner_data_queue=payloads,
    ).run(WorkerContext())
    assert observed_steps == [resume_step, resume_step + 2, resume_step + 5, resume_step + 6]
    # Sampling shared cursors is restricted to emitted windows, never every loop.
    assert ring.size.call_count == len(observed_steps)
    first, first_update, aligned = [payloads.get_nowait() for _ in range(3)]
    assert not first["training_started"] and first["learn_ms"] is None
    assert first_update["training_started"] and first_update["metrics"] == {"loss": 1.0}
    # Sparse actor timings count only actual actor samples, not every train/drain call.
    timings = aligned["learner_timing"]
    assert isinstance(timings, TimingReport)
    root = timings.roots[0]
    assert [node.name for node in root.children] == ["drain", "schedule", "update", "weight_publish"]
    update, publication = root.children[-2:]
    assert update.calls > 0
    assert update.children[0].name == "actor"
    assert update.children[0].total_s / update.children[0].calls == pytest.approx(0.008)
    assert publication.total_s / publication.calls == pytest.approx(0.003)
    assert aligned["learn_ms"] == pytest.approx(update_total or 0.0)
    # Empty polls and unsuccessful decisions still have scopes in the first window.
    first_scopes = {scope.name: scope for scope in first["learner_timing"].roots[0].children}
    assert first_scopes["drain"].calls == 1
    assert first_scopes["schedule"].calls == 1
    assert first_scopes["idle"].calls == 1
    final = payloads.get_nowait()
    assert final["training_started"]
    assert final["updates"] > aligned["updates"]
    assert final["metrics"] == {"loss": 1.0}


@pytest.mark.parametrize("failure_point", ["startup", "sampling", "collector_close"])
def test_collector_failure_stops_peers_and_closes_environment(monkeypatch, failure_point):
    env = Mock()
    env.reset.return_value = (torch.zeros(1, 1), torch.zeros(1, 1))
    collector = Mock()
    from test_fastsac_async_multi import _snapshot

    collector.snapshot_stats.return_value = _snapshot(0, 1.0, 1, 0, 1.0)
    if failure_point == "startup":
        collector.warmup_inference.side_effect = RuntimeError("startup failed")
    elif failure_point == "collector_close":
        collector.close.side_effect = RuntimeError("collector_close failed")
    control = Mock()
    control.stop = failure_point != "sampling"
    control.collector_steps_at.return_value = 0
    events = []

    @contextmanager
    def pin(placement: CpuPlacement) -> Iterator[None]:
        events.append("pinned")
        try:
            yield
        finally:
            events.append("restored")

    def step_once() -> bool:
        events.append("step")
        if events.count("step") == 1:
            return False  # Backpressure must not activate placement.
        if events.count("step") == 2:
            return True
        raise RuntimeError("sampling failed")

    def close_env() -> None:
        events.append("env_close")

    collector.step_once.side_effect = step_once
    env.close.side_effect = close_env
    monkeypatch.setattr("motrix_rl.cpu_scheduling.pinned_primary", pin)
    monkeypatch.setattr(worker, "build_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(worker, "Collector", lambda *args, **kwargs: collector)
    monkeypatch.setattr(worker, "weight_receiver_for", lambda *args: Mock())
    monkeypatch.setattr(worker, "_install_graceful_sigint", lambda control: None)
    task = worker.CollectorWorker(
        env_spec=Mock(sim_device="cpu"),
        cfg=SimpleNamespace(trainer=SimpleNamespace(async_options=SimpleNamespace(idle_sleep_s=0))),
        num_envs=1,
        dims=(1, 1, 1),
        action_scale=torch.ones(1),
        action_bias=torch.zeros(1),
        ring=Mock(),
        weights=Mock(),
        control=control,
        collector_data_queue=queue.Queue(),
        num_iterations=1,
        logging_interval=1,
        is_resume=False,
        seed=7,
        handshake=Mock(),
        collector_device=torch.device("cpu"),
    )

    with pytest.raises(RuntimeError, match=failure_point):
        task.run(WorkerContext(CpuSchedulingSession(CpuPlacement(0, (), (0,)))))

    assert events == (
        ["step", "step", "pinned", "step", "restored", "env_close"] if failure_point == "sampling" else ["env_close"]
    )
    control.set_stop.assert_called_once_with()
    collector.close.assert_called_once_with()
    env.close.assert_called_once_with()


@pytest.mark.parametrize(
    "num_iterations,interval,expected_reports", [(12, 100, [10, 12]), (12, 6, [6, 10, 12]), (3, 100, [3])]
)
def test_collector_publishes_final_partial_window_without_repeating_aligned_report(
    monkeypatch, num_iterations, interval, expected_reports
) -> None:
    env = Mock()
    env.reset.return_value = (torch.zeros(1, 1), torch.zeros(1, 1))
    control = SimpleNamespace(stop=False, steps=0)
    control.collector_steps_at = lambda collector_id: control.steps
    control.set_stop = lambda: setattr(control, "stop", True)
    reports = []
    metrics = CollectorMetrics(num_envs=1, device=torch.device("cpu"))

    class Collector:
        def reset(self, obs, critic_obs):
            pass

        def sync_weights(self):
            pass

        def warmup_inference(self):
            pass

        def step_once(self):
            control.steps += 1
            done = control.steps == num_iterations
            metrics.record_step(
                reward=torch.ones(1),
                done=torch.tensor([done]),
                reward_terms={"alive": torch.ones(1)},
                episode_metrics={
                    "score": EpisodeMetricBatch(torch.tensor([7.0 if done else 0.0]), torch.tensor([int(done)]))
                },
            )
            return True

        def snapshot_stats(self):
            reports.append(control.steps)
            episodes = metrics.snapshot_episodes()
            return CollectorStats(
                collector_id=0,
                episodes=episodes.episodes,
                mean_return=episodes.mean_return,
                mean_episode_length=episodes.mean_episode_length,
                reward_terms=metrics.collect_reward_terms(),
                env_metrics=metrics.collect_env({}),
                diagnostics={},
                timings=TimingReport(),
            )

        def close(self):
            pass

    payloads = queue.Queue()
    monkeypatch.setattr(worker, "build_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(worker, "Collector", lambda *args, **kwargs: Collector())
    monkeypatch.setattr(worker, "weight_receiver_for", lambda *args: Mock())
    monkeypatch.setattr(worker, "_install_graceful_sigint", lambda control: None)
    task = worker.CollectorWorker(
        env_spec=Mock(sim_device="cpu"),
        cfg=SimpleNamespace(trainer=SimpleNamespace(async_options=SimpleNamespace(idle_sleep_s=0))),
        num_envs=1,
        dims=(1, 1, 1),
        action_scale=torch.ones(1),
        action_bias=torch.zeros(1),
        ring=Mock(),
        weights=Mock(),
        control=control,
        collector_data_queue=payloads,
        num_iterations=num_iterations,
        logging_interval=interval,
        is_resume=False,
        seed=7,
        handshake=Mock(),
        collector_device=torch.device("cpu"),
    )
    task.run(WorkerContext())
    assert reports == expected_reports
    # Replacing earlier unconsumed reports preserves increments exactly once.
    final = payloads.get_nowait()
    assert final.env_metrics.episodes == {"score": MetricSummary(7.0, 1)}
    assert final.reward_terms == {"alive": 1.0}
    assert final.episodes == 1
    assert payloads.empty()
    assert control.stop
    env.close.assert_called_once_with()
