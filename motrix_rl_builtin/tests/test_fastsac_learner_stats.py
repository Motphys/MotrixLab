# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import queue

import pytest
import torch
from motrix_rl_builtin.fastsac.async_impl.learner_stats import LearnerStatsPublisher

from motrix_rl.log.tensor_window import TensorMetricWindow
from motrix_rl.log.timing import TimingReport, TimingScope


def publish(stats, metrics, *, step, now=10.0, updates=0, warming=False):
    stats.publish(
        step,
        now=now,
        warming=warming,
        updates=updates,
        buffer_size=12,
        buffer_capacity=24,
        ring_fill=[None, 2],
        weight_version=7,
        metrics_window=metrics,
    )


@pytest.mark.parametrize("resume_step", [0, 12])
def test_initial_first_update_and_resume_keep_aligned_schedule(resume_step):
    output = queue.Queue()
    metrics = TensorMetricWindow({"loss": "range"})
    stats = LearnerStatsPublisher(output, rank=2, interval=10, resume_step=resume_step, now=0)
    assert stats.due(resume_step)
    publish(stats, metrics, step=resume_step, warming=True)
    initial = output.get_nowait()
    assert initial["rank"] == 2
    assert initial["metrics"] is None
    assert not initial["training_started"]
    assert not stats.due(resume_step + 1)
    metrics.record("loss", torch.tensor(4.0))
    stats.record_decision(
        TimingReport((TimingScope("update", 0.2, 1), TimingScope("weight_publish", 0.002, 1))), trained=True
    )
    assert stats.due(resume_step + 1)
    publish(stats, metrics, step=resume_step + 1, now=11, updates=1)
    first_update = output.get_nowait()
    assert first_update["training_started"]
    assert first_update["metrics"] == {"loss": 4, "loss_min": 4, "loss_max": 4}
    boundary = (resume_step // 10 + 1) * 10
    assert not stats.due(boundary - 1)
    assert stats.due(boundary)


def test_sparse_timings_publish_total_and_utilization_anchor():
    output = queue.Queue()
    metrics = TensorMetricWindow({})
    stats = LearnerStatsPublisher(output, rank=0, interval=100, resume_step=0, now=0)
    stats.anchor_record(100)
    stats.anchor_record(101)  # Later drains must not move the measurement origin.
    stats.record_drain(0.01)
    stats.record_drain(0.03)
    stats.record_idle(0.04)
    stats.record_idle(0.06)
    first = TimingScope("compute", 0.020, 1, (TimingScope("actor", 0.008, 1),))
    second = TimingScope("compute", 0.040, 1, (TimingScope("critic", 0.004, 1),))
    stats.record_decision(
        TimingReport((TimingScope("update", 0.1, 1, first.children), TimingScope("weight_publish", 0.002, 1))),
        trained=True,
    )
    stats.record_decision(
        TimingReport((TimingScope("update", 0.3, 1, second.children), TimingScope("weight_publish", 0.006, 1))),
        trained=True,
    )
    stats.record_cycle(0.2)
    stats.record_cycle(0.4)
    publish(stats, metrics, step=3, now=102, updates=8)
    payload = output.get_nowait()
    assert payload["learn_pct"] == pytest.approx(20)
    assert payload["learn_ms"] == pytest.approx(200)
    root = payload["learner_timing"].roots[0]
    assert root.total_s == pytest.approx(0.6) and root.calls == 2
    drain, idle, update, publication = root.children
    assert [node.total_s for node in (drain, idle)] == pytest.approx([0.04, 0.1])
    assert idle.calls == 2
    assert drain.calls == 2 and update.calls == 2
    assert update.total_s == pytest.approx(0.4)
    assert {node.name: node.total_s for node in update.children} == {"actor": 0.008, "critic": 0.004}
    assert publication.total_s == pytest.approx(0.008)
    assert payload["buffer_size"] == 12
    assert payload["buffer_capacity"] == 24
    assert payload["ring_fill"] == [None, 2]
    assert payload["weight_version"] == 7


def test_full_queue_drops_and_resets_window_then_final_partial_reports_new_samples():
    output = queue.Queue(maxsize=1)
    output.put_nowait("busy")
    metrics = TensorMetricWindow({"loss": "mean"})
    stats = LearnerStatsPublisher(output, rank=0, interval=10, resume_step=0, now=0)
    metrics.record("loss", torch.tensor(99.0))
    stats.record_decision(
        TimingReport(
            (
                TimingScope("update", 0.9, 1, (TimingScope("actor", 0.099, 1),)),
                TimingScope("weight_publish", 0.009, 1),
            )
        ),
        trained=True,
    )
    publish(stats, metrics, step=2, now=1, updates=1)
    assert not stats.due(2)
    assert output.get_nowait() == "busy"
    metrics.record("loss", torch.tensor(3.0))
    stats.record_decision(
        TimingReport(
            (
                TimingScope("update", 0.1, 1, (TimingScope("critic", 0.004, 1),)),
                TimingScope("weight_publish", 0.001, 1),
            )
        ),
        trained=True,
    )
    assert not stats.due(3)
    # Explicit final publication flushes a short window even before the next boundary.
    publish(stats, metrics, step=3, now=2, updates=2)
    final = output.get_nowait()
    assert final["metrics"] == {"loss": 3}
    assert final["learn_ms"] == pytest.approx(100)
    assert final["learn_pct"] == pytest.approx(10)
    update, publication = final["learner_timing"].roots[0].children
    assert update.children[0].name == "critic"
    assert publication.name == "weight_publish"


def test_empty_final_publication_preserves_last_panel_timing_window():
    from motrix_rl.console.panel import TrainingPanelSession

    output = queue.Queue()
    stats = LearnerStatsPublisher(output, rank=0, interval=1, resume_step=0, now=0)
    stats.record_drain(0.1)
    stats.record_cycle(0.2)
    metrics = TensorMetricWindow({})
    publish(stats, metrics, step=1, now=0.2)
    first = output.get_nowait()
    publish(stats, metrics, step=1, now=0.3)
    final = output.get_nowait()
    assert final["learner_timing"] == TimingReport()
    assert final["buffer_size"] == first["buffer_size"]

    session = TrainingPanelSession(interval_seconds=0)
    try:
        panel = session.metrics_panel(total_iterations=1)
        panel.record_timings(first["learner_timing"])
        measured = panel.snapshot().timings
        panel.record_timings(final["learner_timing"])
        assert panel.snapshot().timings == measured
        assert measured[0].duration_ms == 200.0
        assert measured[0].children[0].duration_ms == 100.0
    finally:
        session.close()


def test_no_train_decision_keeps_gate_and_wait_without_inflating_update_utilization():
    output = queue.Queue()
    stats = LearnerStatsPublisher(output, rank=0, interval=1, resume_step=0, now=0)
    stats.record_decision(
        TimingReport((TimingScope("schedule", 0.1, 1), TimingScope("data_wait", 0.4, 1))), trained=False
    )
    stats.record_cycle(0.5)
    publish(stats, TensorMetricWindow({}), step=1, now=0.5)
    payload = output.get_nowait()
    assert payload["learn_ms"] is None and payload["learn_pct"] == 0.0
    assert not payload["training_started"]
    assert [scope.name for scope in payload["learner_timing"].roots[0].children] == ["schedule", "data_wait"]
