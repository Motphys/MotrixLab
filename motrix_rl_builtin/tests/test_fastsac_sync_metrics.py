# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Sync metric naming, optional observations and completed-batch timing semantics."""

from types import SimpleNamespace

import pytest
from motrix_rl_builtin.fastsac.sync.metrics import metric_values
from test_fastsac_live_metrics import _train_sync

from motrix_rl.log.collector_stats import CollectorStats


def _collector(*, mean_return=None, mean_length=None):
    return CollectorStats(
        collector_id=0,
        episodes=0 if mean_return is None else 5,
        mean_return=mean_return,
        mean_episode_length=mean_length,
        env_metrics={"height": 0.75},
        reward_terms={"alive": 0.5},
        diagnostics={},
        timings=(),
    )


@pytest.mark.parametrize("collect_s", [0.0, 0.125])
def test_warmup_metrics_preserve_zero_timings_and_omit_missing_observations(collect_s):
    values = metric_values(
        warming=True,
        collector=_collector(),
        reward_mean=0.0,
        buffer_size=6,
        buffer_capacity=24,
        collect_s=collect_s,
        learn_s=0.0,
        train=None,
    )

    assert values == {
        "learner/replay_warming": 1.0,
        "collector/reward_mean": 0.0,
        "learner/buffer_size": 6,
        "learner/buffer_capacity": 24,
        "learner/learn_percent": 0.0,
        "timing/collector/total_s": collect_s,
        "timing/learner/total_s": 0.0,
        "env/height": 0.75,
        "reward/alive": 0.5,
    }


def test_metric_labels_keep_recent_episode_means_and_phase_percent_semantics():
    values = metric_values(
        warming=False,
        collector=_collector(mean_return=10.0, mean_length=8.0),
        reward_mean=2.0,
        buffer_size=12,
        buffer_capacity=24,
        collect_s=0.25,
        learn_s=0.75,
        train={"qf_loss": 0.125, "actor_loss": -1.5},
    )

    assert values["episode/recent_return_mean"] == 10.0
    assert values["episode/recent_length_mean"] == 8.0
    assert values["collector/reward_mean"] == 2.0
    assert values["learner/learn_percent"] == 75.0
    assert values["train/qf_loss"] == 0.125
    assert values["train/actor_loss"] == -1.5
    assert values["learner/replay_warming"] == 0.0


def test_sync_timing_means_include_warmup_batches_and_reset_at_observation(tmp_path, monkeypatch):
    from motrix_rl_builtin.fastsac.sync import train

    # First window: three warmup batches (collect=1, learn=0), then one
    # training batch (collect=1, learn=4). Second window is all training.
    ticks = iter([0, 1, 1, 2, 2, 3, 3, 4, 4, 8] + [8, 9, 9, 13, 13, 14, 14, 18, 18, 19, 19, 23, 23, 24, 24, 28])
    monkeypatch.setattr(train, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    sink, _ = _train_sync(tmp_path, monkeypatch, logging_interval=4)
    records = {record["step"]: record["data"] for record in sink.records if record["kind"] == "scalars"}

    assert records[4]["timing/collector/total_s"] == 1.0
    assert records[4]["timing/learner/total_s"] == 1.0
    assert records[4]["learner/learn_percent"] == 50.0
    assert records[8]["timing/collector/total_s"] == 1.0
    assert records[8]["timing/learner/total_s"] == 4.0
    assert records[8]["learner/learn_percent"] == 80.0


def test_sync_warmup_window_reports_zero_learner_time(tmp_path, monkeypatch):
    from motrix_rl_builtin.fastsac.sync import train

    ticks = iter(range(100))
    monkeypatch.setattr(train, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    sink, _ = _train_sync(tmp_path, monkeypatch, logging_interval=2)
    first = next(record["data"] for record in sink.records if record["kind"] == "scalars")

    assert first["timing/collector/total_s"] == 1.0
    assert first["timing/learner/total_s"] == 0.0
    assert first["learner/learn_percent"] == 0.0
