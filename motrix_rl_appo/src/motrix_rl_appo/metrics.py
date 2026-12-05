# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Canonical APPO observations shared by terminal and persisted metrics."""

from collections.abc import Mapping
from dataclasses import dataclass

from motrix_rl_appo.collector import CollectorMetrics


@dataclass(frozen=True)
class StageTimings:
    """Measured host durations, in seconds; update includes optimize and publish.

    ``wait_s`` is the learner's idle time before this chunk became available;
    it is excluded from ``processing_s`` because it does not consume host work.
    """

    ingest_s: float
    optimize_s: float
    weight_publish_s: float
    update_s: float
    wait_s: float

    @property
    def processing_s(self) -> float:
        return self.ingest_s + self.update_s


TIMING_KEYS = (
    "timing/collector",
    "timing/collector/rollout",
    "timing/collector/publish",
    "timing/learner/ingest",
    "timing/learner/update/optimize",
    "timing/learner/update/weight_publish",
    "timing/learner/update",
    "timing/learner",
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
        # All timing values are seconds, independent of scope names. The
        # subtree nests under rollout but reports per-call means (one
        # env.step), so only its internal shares are directly comparable.
        | {f"timing/collector/rollout/env/{key}": value for key, value in collector.env_timings.items()}
        | {
            "collector/weight_lag": float(collector.published_version - collector.weight_version),
            "collector/queue_depth": float(queue_depth),
            # The collector cycle is rollout (gather + inference) plus the
            # ring-publication wait of the previous chunk; publish_s is the
            # learner-bound backpressure signal.
            "timing/collector": collector.latency_s + collector.publish_s,
            "timing/collector/rollout": collector.latency_s,
            "timing/collector/publish": collector.publish_s,
            "timing/learner/wait": timings.wait_s,
            "timing/learner/ingest": timings.ingest_s,
            "timing/learner/update/optimize": timings.optimize_s,
            "timing/learner/update/weight_publish": timings.weight_publish_s,
            "timing/learner/update": timings.update_s,
            "timing/learner": timings.processing_s,
        }
    )
