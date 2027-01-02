# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import torch

from motrix_env_core.rl.metrics import CollectedMetrics, EpisodeMetricBatch, MetricSummary, merge_collected_metrics
from motrix_rl.log.metric_buffer import MetricBuffer


def test_record_owns_reused_step_tensors_without_reduction_or_host_conversion(monkeypatch) -> None:
    buffer = MetricBuffer()
    total = torch.tensor([2.0, 0.0, 6.0], dtype=torch.float64, requires_grad=True)
    count = torch.tensor([1, 0, 1])
    metrics = {"tracking/error": EpisodeMetricBatch(total=total, count=count)}

    def forbid_reduction(*args, **kwargs):
        raise AssertionError("record must retain full-batch tensors without reduction or host conversion")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", forbid_reduction)
        patch.setattr(torch.Tensor, "sum", forbid_reduction)
        patch.setattr(torch.Tensor, "mean", forbid_reduction)
        buffer.record(metrics)
        with torch.no_grad():
            total.copy_(torch.tensor([0.0, 10.0, 0.0]))
        count.copy_(torch.tensor([0, 1, 0]))
        buffer.record(metrics)
        # Simulate the next step clearing/reusing the same borrowed buffers.
        with torch.no_grad():
            total.zero_()
        count.zero_()
        metrics.clear()

    assert buffer.collect({}) == CollectedMetrics(episodes={"tracking/error": MetricSummary(18.0, 3)})
    assert buffer.collect({}) == CollectedMetrics()


def test_collect_snapshots_latest_gauges_without_interpreting_names() -> None:
    buffer = MetricBuffer()
    gauges = {"episode/score/count": 0.5, "env/episode/score": 9.0}
    first = buffer.collect(gauges)
    gauges["episode/score/count"] = 1.0
    gauges["later"] = 7.0
    second = buffer.collect(gauges)
    gauges.clear()

    assert first == CollectedMetrics(gauges={"episode/score/count": 0.5, "env/episode/score": 9.0})
    assert second == CollectedMetrics(gauges={"episode/score/count": 1.0, "env/episode/score": 9.0, "later": 7.0})
    assert buffer.collect({}) == CollectedMetrics()


def test_collection_windows_merge_host_totals_with_episode_weighting() -> None:
    buffer = MetricBuffer()
    buffer.record({"score": EpisodeMetricBatch(total=torch.tensor([2.0, 6.0]), count=torch.tensor([1, 1]))})
    first = buffer.collect({"gauge": 1.0})
    buffer.record({"score": EpisodeMetricBatch(total=torch.tensor([10.0, 0.0]), count=torch.tensor([1, 0]))})
    second = buffer.collect({"gauge": 4.0})

    assert first == CollectedMetrics(gauges={"gauge": 1.0}, episodes={"score": MetricSummary(8.0, 2)})
    assert second == CollectedMetrics(gauges={"gauge": 4.0}, episodes={"score": MetricSummary(10.0, 1)})
    assert merge_collected_metrics(first, second) == CollectedMetrics(
        gauges={"gauge": 4.0}, episodes={"score": MetricSummary(18.0, 3)}
    )
    assert buffer.collect({}) == CollectedMetrics()


def test_zero_count_and_missing_metric_observations_do_not_leak_across_windows() -> None:
    buffer = MetricBuffer()
    buffer.record({"empty": EpisodeMetricBatch(total=torch.zeros(3), count=torch.zeros(3, dtype=torch.int64))})
    buffer.record({})
    buffer.record({"score": EpisodeMetricBatch(total=torch.tensor([8.0]), count=torch.tensor([2]))})
    assert buffer.collect({}) == CollectedMetrics(episodes={"score": MetricSummary(8.0, 2)})
    buffer.record({"score": EpisodeMetricBatch(total=torch.tensor([3.0]), count=torch.tensor([1]))})
    assert buffer.collect({}) == CollectedMetrics(episodes={"score": MetricSummary(3.0, 1)})
