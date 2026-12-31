# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from motrix_env_core.rl.metrics import MetricSummary
from motrix_rl.log.accumulator import MetricAccumulator


@pytest.mark.parametrize("reduction", ["last", "mean"])
def test_summaries_merge_with_counts_and_snapshot_does_not_drain(reduction) -> None:
    accumulator = MetricAccumulator(default_reduction=reduction)
    first = {"tracking/error": MetricSummary(4.0, 2)}
    accumulator.record(first)
    assert accumulator.snapshot() == {"tracking/error": 2.0}
    assert accumulator.snapshot() == {"tracking/error": 2.0}
    accumulator.record({"tracking/error": MetricSummary(10.0, 1)})
    accumulator.record({"loss": 3.0})
    assert accumulator.snapshot() == {"tracking/error": 14.0 / 3.0, "loss": 3.0}
    assert first == {"tracking/error": MetricSummary(4.0, 2)}
    accumulator.clear()
    assert not accumulator
    assert accumulator.snapshot() == {}
    accumulator.record({"tracking/error": MetricSummary(28.0, 4)})
    assert accumulator.snapshot() == {"tracking/error": 7.0}


def test_gauges_keep_mean_and_last_reductions() -> None:
    accumulator = MetricAccumulator(reductions={"mean": "mean"})
    accumulator.record({"mean": 2.0, "last": 2.0})
    accumulator.record({"mean": 4.0, "last": 4.0})
    accumulator.record({"mean": [6.0, 8.0]})
    assert accumulator.snapshot() == {"mean": 5.0, "last": 4.0}


def test_gauge_names_are_literal_even_when_they_end_with_sum_and_count() -> None:
    accumulator = MetricAccumulator(reductions={"episode/score/sum": "mean"})
    for value in (2.0, 4.0):
        accumulator.record({"episode/score/sum": value, "episode/score/count": 1.0})
    assert accumulator.snapshot() == {"episode/score/sum": 3.0, "episode/score/count": 1.0}


def test_discard_drops_selected_summary_and_preserves_other_observations() -> None:
    accumulator = MetricAccumulator()
    accumulator.record({"loss": 5.0, "score": MetricSummary(4.0, 2)})
    accumulator.discard(["score"])
    assert accumulator.snapshot() == {"loss": 5.0}
    accumulator.discard(["loss"])
    assert not accumulator


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_samples_are_not_filtered_from_summaries_or_gauges(value) -> None:
    accumulator = MetricAccumulator(reductions={"mean": "mean"})
    accumulator.record({"score": MetricSummary(value, 2)})
    accumulator.record({"score": MetricSummary(1.0, 1)})
    accumulator.record({"last": value, "mean": [value]})
    values = accumulator.snapshot()
    for key in ("score", "last", "mean"):
        if math.isnan(value):
            assert math.isnan(values[key])
        else:
            assert values[key] == value


def test_empty_samples_add_nothing_and_zero_count_has_no_mean() -> None:
    accumulator = MetricAccumulator()
    accumulator.record({"loss": []})
    accumulator.record({})
    assert not accumulator
    assert accumulator.snapshot() == {}
    accumulator.record({"score": MetricSummary(0.0, 0)})
    assert accumulator.snapshot() == {}


@pytest.mark.parametrize("first,second", [(2.0, MetricSummary(4.0, 2)), (MetricSummary(4.0, 2), [2.0])])
def test_same_key_cannot_mix_gauges_and_summaries(first, second) -> None:
    accumulator = MetricAccumulator()
    accumulator.record({"score": first})
    with pytest.raises(ValueError, match="score"):
        accumulator.record({"score": second})
    assert accumulator.snapshot() == {"score": 2.0}


def test_pending_window_owns_summary_mapping() -> None:
    accumulator = MetricAccumulator()
    summaries = {"score": MetricSummary(4.0, 2)}
    accumulator.record(summaries)
    summaries.clear()
    assert accumulator.snapshot() == {"score": 2.0}
