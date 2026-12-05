# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
from motrix_rl_appo.collector import CollectorMetrics
from motrix_rl_appo.metrics import TIMING_KEYS, StageTimings, metric_values

from motrix_rl.console.panel import TrainingPanelSession
from motrix_rl.log.live import MotrixLiveLogger
from motrix_rl.log.training_logger import TrainingLogger
from motrix_rl.log.training_metrics import TrainingMetrics


def test_canonical_latest_scalars_and_mean_timings_share_recent_episode_snapshot(monkeypatch) -> None:
    emitted = []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(values))
    log = TrainingLogger(
        "unused", MotrixLiveLogger.disabled(), interval=2, reductions=dict.fromkeys(TIMING_KEYS, "mean")
    )
    session = TrainingPanelSession(interval_seconds=0)
    frames = []
    monkeypatch.setattr(session, "_draw", lambda stats: frames.append(stats))
    panel = session.metrics_panel(
        total_iterations=2, reductions=log.reductions, default_reduction=log.default_reduction
    )
    output = TrainingMetrics([log, panel], initial_iteration=log.iteration, initial_env_steps=log.env_steps)
    for iteration, returns in ((1, list(range(101))), (2, [])):
        values = metric_values(
            {"loss": float(iteration), "new_metric": 0.5},
            CollectorMetrics(returns, [10] * len(returns), iteration * 0.1, 2, 5, {"height": 0.4}, {"alive": 0.75}),
            StageTimings(iteration * 0.01, 0.02, 0.005, 0.03, 0.01),
            queue_depth=3,
        )
        output.record_episodes(returns, [10] * len(returns))
        output.record(values)
        output.advance(env_steps=8)
        output.flush()
    assert len(emitted) == 1
    values = emitted[0]
    assert values["train/loss"] == 2.0 and values["train/new_metric"] == 0.5
    assert values["env/height"] == 0.4
    assert values["reward/alive"] == 0.75
    assert frames[-1].metrics["reward/alive"] == 0.75
    assert values["collector/queue_depth"] == 3.0 and values["collector/weight_lag"] == 3.0
    # Latest recent-100 mean, NOT mean of per-observation means (or interval samples).
    assert values["episode/recent_return_mean"] == 50.5
    assert "episode/completed" not in values
    assert values["timing/collector/rollout_s"] == pytest.approx(0.15)
    assert values["timing/learner/ingest_s"] == pytest.approx(0.015)
    assert values["timing/learner/update_s"] == pytest.approx(0.03)
    assert values["timing/learner/total_s"] == pytest.approx(0.045)


def test_observation_mapping_owns_values_without_extra_state() -> None:
    metrics = {"loss": 1.0}
    values = metric_values(
        metrics, CollectorMetrics([], [], 0.1, 0, 0, {}, {}), StageTimings(0, 0, 0, 0, 0), queue_depth=0
    )
    metrics["loss"] = 9.0
    assert values["train/loss"] == 1.0
    assert "episode/recent_return_mean" not in values
