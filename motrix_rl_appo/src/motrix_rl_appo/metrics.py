# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Canonical APPO observations shared by terminal and persisted metrics."""

from collections.abc import Mapping
from dataclasses import dataclass

from motrix_rl.log.timing import TimingReport, TimingScope
from motrix_rl_appo.collector import CollectorMetrics


@dataclass(frozen=True)
class StageTimings:
    """Host wall durations in seconds; update includes optimize and weight publication.

    The measured learner root includes wait and ingest (including collector
    sideband receipt), without introducing extra CUDA synchronization.
    """

    ingest_s: float
    optimize_s: float
    weight_publish_s: float
    update_s: float
    wait_s: float
    total_s: float


def timing_report(collector: CollectorMetrics, timings: StageTimings) -> TimingReport:
    """Combine independently measured collector and learner roots, preserving counts."""
    learner = TimingScope(
        "learner",
        timings.total_s,
        1,
        (
            TimingScope("wait", timings.wait_s, 1),
            TimingScope("ingest", timings.ingest_s, 1),
            TimingScope(
                "update",
                timings.update_s,
                1,
                (
                    TimingScope("optimize", timings.optimize_s, 1),
                    TimingScope("weight_publish", timings.weight_publish_s, 1),
                ),
            ),
        ),
    )
    return TimingReport(roots=(*collector.timings.roots, learner))


def metric_values(
    learner_metrics: Mapping[str, float],
    collector: CollectorMetrics,
    *,
    queue_depth: int,
) -> dict[str, float]:
    """Map scalar observations without owning progress, episodes, or timing trees."""
    return (
        {f"train/{key}": value for key, value in learner_metrics.items()}
        | {f"env/{key}": value for key, value in collector.env_metrics.items()}
        | {f"reward/{key}": value for key, value in collector.reward_terms.items()}
        | {
            "collector/weight_lag": float(collector.published_version - collector.weight_version),
            "collector/queue_depth": float(queue_depth),
        }
    )
