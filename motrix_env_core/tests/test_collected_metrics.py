# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Host snapshots preserve literal names and additive episode statistics."""

import pickle

from motrix_env_core.rl.metrics import CollectedMetrics, MetricSummary, merge_collected_metrics


def test_merge_preserves_names_latest_gauges_and_episode_weighting() -> None:
    previous = CollectedMetrics(
        gauges={"latest/count": 1.0, "retained": 2.0},
        episodes={"contacts": MetricSummary(6.0, 2), "contacts/count": MetricSummary(8.0, 1)},
    )
    current = CollectedMetrics(
        gauges={"latest/count": 4.0},
        episodes={"contacts": MetricSummary(30.0, 3), "contacts/sum": MetricSummary(10.0, 2)},
    )
    merged = merge_collected_metrics(previous, current)
    assert merged.gauges == {"latest/count": 4.0, "retained": 2.0}
    assert merged.episodes == {
        "contacts": MetricSummary(36.0, 5),
        "contacts/count": MetricSummary(8.0, 1),
        "contacts/sum": MetricSummary(10.0, 2),
    }
    assert previous.episodes["contacts"] == MetricSummary(6.0, 2)
    assert current.episodes["contacts"] == MetricSummary(30.0, 3)
    merged.gauges.clear()
    merged.episodes.clear()
    assert previous.gauges == {"latest/count": 1.0, "retained": 2.0}
    assert len(previous.episodes) == len(current.episodes) == 2


def test_collected_metrics_empty_defaults_are_owned_and_pickle_round_trips() -> None:
    first, second = CollectedMetrics(), CollectedMetrics()
    assert first == second == CollectedMetrics(gauges={}, episodes={})
    assert first.gauges is not second.gauges
    assert first.episodes is not second.episodes
    populated = CollectedMetrics(gauges={"step/value": 2.0}, episodes={"value": MetricSummary(6.0, 3)})
    assert pickle.loads(pickle.dumps(populated)) == populated
