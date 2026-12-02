# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Canonical APPO observations shared by terminal and persisted metrics."""

from collections.abc import Mapping
from dataclasses import dataclass

from motrix_rl_appo.collector import CollectorMetrics


@dataclass(frozen=True)
class StageTimings:
    """Measured host durations, in seconds; update includes optimize and publish."""

    ingest_s: float
    optimize_s: float
    weight_publish_s: float
    update_s: float

    @property
    def processing_s(self) -> float:
        return self.ingest_s + self.update_s


TIMING_KEYS = (
    "timing/collector/total_s",
    "timing/collector/rollout_s",
    "timing/learner/ingest_s",
    "timing/learner/update/optimize_s",
    "timing/learner/update/weight_publish_s",
    "timing/learner/update_s",
    "timing/learner/total_s",
)


def metric_values(
    learner_metrics: Mapping[str, float],
    collector: CollectorMetrics,
    timings: StageTimings,
    *,
    queue_depth: int,
) -> dict[str, float]:
    """Map APPO sources to canonical keys without owning progress or episode state."""
    return (
        {f"train/{key}": value for key, value in learner_metrics.items()}
        | {f"env/{key}": value for key, value in collector.env_metrics.items()}
        | {f"reward/{key}": value for key, value in collector.reward_terms.items()}
        | {
            "collector/weight_lag": float(collector.published_version - collector.weight_version),
            "collector/queue_depth": float(queue_depth),
            "timing/collector/total_s": collector.latency_s,
            "timing/collector/rollout_s": collector.latency_s,
            "timing/learner/ingest_s": timings.ingest_s,
            "timing/learner/update/optimize_s": timings.optimize_s,
            "timing/learner/update/weight_publish_s": timings.weight_publish_s,
            "timing/learner/update_s": timings.update_s,
            "timing/learner/total_s": timings.processing_s,
        }
    )
