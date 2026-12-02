# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Stateless projection of synchronous FastSAC observations to canonical metrics."""

from collections.abc import Mapping

from motrix_rl.log.collector_stats import CollectorStats


def metric_values(
    *,
    warming: bool,
    collector: CollectorStats,
    reward_mean: float,
    buffer_size: int,
    buffer_capacity: int,
    collect_s: float,
    learn_s: float,
    train: Mapping[str, float] | None,
) -> dict[str, float]:
    """Project one observation window; phase seconds are means per completed batch.

    Reward mean is the latest batch's raw reward, buffer counts are transitions,
    and episode means retain the collector's recent completed-episode semantics.
    Missing episode/train observations are omitted, not filled with zero.
    """
    values = {
        "learner/replay_warming": float(warming),
        "collector/reward_mean": reward_mean,
        "learner/buffer_size": buffer_size,
        "learner/buffer_capacity": buffer_capacity,
        "learner/learn_percent": 100.0 * learn_s / max(collect_s + learn_s, 1e-9),
        "timing/collector/total_s": collect_s,
        "timing/learner/total_s": learn_s,
        **{f"env/{key}": value for key, value in collector.env_metrics.items()},
        **{f"reward/{key}": value for key, value in collector.reward_terms.items()},
        **{f"train/{key}": value for key, value in (train or {}).items()},
    }
    if collector.mean_return is not None:
        values["episode/recent_return_mean"] = collector.mean_return
    if collector.mean_episode_length is not None:
        values["episode/recent_length_mean"] = collector.mean_episode_length
    return values
