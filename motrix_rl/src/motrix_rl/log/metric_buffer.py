# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector-owned episode tensors, reduced only at host logging boundaries."""

from collections.abc import Mapping

from motrix_env_core.rl.metrics import CollectedMetrics, EpisodeMetricBatch, MetricSummary


def env_metric_values(metrics: CollectedMetrics, *, gauge_prefix: str = "") -> dict[str, float | MetricSummary]:
    """Adapt environment summaries to literal log keys without reducing them."""
    return {f"{gauge_prefix}{name}": value for name, value in metrics.gauges.items()} | {
        f"env/episode/{name}": summary for name, summary in metrics.episodes.items()
    }


class MetricBuffer:
    """Own completed-episode increments between collection boundaries.

    The collector records ``state.episode_metrics`` once per transition, after
    any explicit resets and before the next step/reset reuses its borrowed
    tensors. Each metric retains its source device and batch layout; different
    metrics may reside on different devices. A buffer belongs to one collector,
    whose per-metric device and batch layout remain fixed.

    Gauges are deliberately not retained here: at the logging boundary call
    ``buffer.collect(state.process_metrics())`` with the latest state. This
    avoids both per-step gauge reductions and retaining a mutable live view.
    Independent collectors merge their collected host summaries with
    ``merge_collected_metrics`` rather than sharing borrowed device buffers.
    """

    def __init__(self) -> None:
        self._episodes: dict[str, EpisodeMetricBatch] = {}

    def record(self, episodes: Mapping[str, EpisodeMetricBatch]) -> None:
        """Copy/add full-batch raw tensors without reduction or host conversion."""
        for name, metric in episodes.items():
            previous = self._episodes.get(name)
            if previous is None:
                self._episodes[name] = EpisodeMetricBatch(
                    total=metric.total.detach().clone(),
                    count=metric.count.detach().clone(),
                )
            else:
                previous.total.add_(metric.total.detach())
                previous.count.add_(metric.count.detach())

    def collect(self, gauges: Mapping[str, float]) -> CollectedMetrics:
        """Snapshot latest scalar gauges, reduce completed episodes, and drain.

        Returned mappings and host values are owned by the result and remain
        valid across later records/collections. Zero-count metrics contribute
        no observation; every completed episode otherwise keeps equal weight.
        """
        episodes: dict[str, MetricSummary] = {}
        for name, metric in self._episodes.items():
            count = int(metric.count.sum().item())
            if count:
                episodes[name] = MetricSummary(total=float(metric.total.sum().item()), count=count)
        result = CollectedMetrics(gauges=dict(gauges), episodes=episodes)
        self._episodes.clear()
        return result
