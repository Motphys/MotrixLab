# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Raw episode samples and owned host-side collection results."""

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class EpisodeMetricBatch:
    """Borrowed completed-episode statistics for one transition.

    ``total`` (float64) and ``count`` (int64) have shape ``(num_envs,)``.
    Each row adds the reduced values and number of episodes ended in that lane
    during this step/reset boundary; zero counts indicate no completed episode.
    Buffers belong to the environment and must be consumed or copied before
    the next step, initialization, or reset. No batch reduction happens here.
    """

    total: torch.Tensor
    count: torch.Tensor


@dataclass(frozen=True)
class MetricSummary:
    """Additive total and sample count, projected to a mean at output time."""

    total: float
    count: int


@dataclass(frozen=True)
class CollectedMetrics:
    """Latest gauges and drained episode statistics keyed by literal metric names.

    Episode keys are the original configured names. The logging boundary adds
    its environment-episode namespace and computes means; no name suffix encodes metadata.
    The mappings are owned snapshots and must be treated as read-only.
    """

    gauges: dict[str, float] = field(default_factory=dict)
    episodes: dict[str, MetricSummary] = field(default_factory=dict)


def merge_collected_metrics(previous: CollectedMetrics, current: CollectedMetrics) -> CollectedMetrics:
    """Merge snapshots without mutating either input or owning a logging window.

    Latest gauges overwrite earlier gauges by name. Completed-episode totals
    and counts add, preserving episode weighting across collection boundaries.
    """
    episodes = dict(previous.episodes)
    for name, metric in current.episodes.items():
        if name in episodes:
            earlier = episodes[name]
            episodes[name] = MetricSummary(earlier.total + metric.total, earlier.count + metric.count)
        else:
            episodes[name] = metric
    return CollectedMetrics(gauges=previous.gauges | current.gauges, episodes=episodes)
