# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import queue

import pytest
import torch
from motrix_rl_builtin.fastsac.async_impl.learner_stats import LearnerStatsPublisher

from motrix_rl.log.tensor_window import TensorMetricWindow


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
    stats.record_train(0.2, breakdown_ms={"total": 150}, publish_ms=2)
    assert stats.due(resume_step + 1)
    publish(stats, metrics, step=resume_step + 1, now=11, updates=1)
    first_update = output.get_nowait()
    assert first_update["training_started"]
    assert first_update["metrics"] == {"loss": 4, "loss_min": 4, "loss_max": 4}
    boundary = (resume_step // 10 + 1) * 10
    assert not stats.due(boundary - 1)
    assert stats.due(boundary)


@pytest.mark.parametrize("sample_total", [False, True])
def test_sparse_timings_publish_total_and_utilization_anchor(sample_total):
    output = queue.Queue()
    metrics = TensorMetricWindow({})
    stats = LearnerStatsPublisher(output, rank=0, interval=100, resume_step=0, now=0)
    stats.anchor_record(100)
    stats.anchor_record(101)  # Later drains must not move the measurement origin.
    stats.record_drain(0.01)
    stats.record_drain(0.03)
    stats.record_idle(0.04, ring_empty=True)
    stats.record_idle(0.06, ring_empty=False)
    first = {"actor": 8.0, **({"total": 20.0} if sample_total else {})}
    second = {"critic": 4.0, **({"total": 40.0} if sample_total else {})}
    stats.record_train(0.1, breakdown_ms=first, publish_ms=2)
    stats.record_train(0.3, breakdown_ms=second, publish_ms=6)
    publish(stats, metrics, step=3, now=102, updates=8)
    payload = output.get_nowait()
    assert payload["learn_pct"] == pytest.approx(20)
    assert payload["learn_ms"] == pytest.approx(200)
    drain, ring_wait, gate_wait, update = payload["learner_timing"]
    assert [node.duration_ms for node in (drain, ring_wait, gate_wait)] == pytest.approx([20, 40, 60])
    assert update.duration_ms == (34 if sample_total else None)
    assert {node.name: node.duration_ms for node in update.children} == {"actor": 8, "critic": 4, "publish": 4}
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
    stats.record_train(0.9, breakdown_ms={"actor": 99}, publish_ms=9)
    publish(stats, metrics, step=2, now=1, updates=1)
    assert not stats.due(2)
    assert output.get_nowait() == "busy"
    metrics.record("loss", torch.tensor(3.0))
    stats.record_train(0.1, breakdown_ms={"critic": 4}, publish_ms=1)
    assert not stats.due(3)
    # Explicit final publication flushes a short window even before the next boundary.
    publish(stats, metrics, step=3, now=2, updates=2)
    final = output.get_nowait()
    assert final["metrics"] == {"loss": 3}
    assert final["learn_ms"] == pytest.approx(100)
    assert final["learn_pct"] == pytest.approx(10)
    update = final["learner_timing"][-1]
    assert {node.name for node in update.children} == {"critic", "publish"}
