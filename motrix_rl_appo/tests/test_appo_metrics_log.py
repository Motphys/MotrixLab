# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
from motrix_rl_appo.collector import CollectorReport
from motrix_rl_appo.metrics import StageTimings, metric_values, timing_report

from motrix_env_core.rl.metrics import CollectedMetrics
from motrix_rl.console.panel import TrainingPanelSession
from motrix_rl.log.live import MotrixLiveLogger
from motrix_rl.log.metric_buffer import env_metric_values
from motrix_rl.log.timing import TimingReport, TimingScope
from motrix_rl.log.training_logger import TrainingLogger
from motrix_rl.log.training_metrics import TrainingMetrics


def test_canonical_latest_scalars_and_mean_timings_share_recent_episode_snapshot(monkeypatch) -> None:
    emitted = []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(values))
    log = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=2)
    session = TrainingPanelSession(interval_seconds=0)
    frames = []
    monkeypatch.setattr(session, "_draw", lambda stats: frames.append(stats))
    panel = session.metrics_panel(total_iterations=2)
    output = TrainingMetrics([log, panel], initial_iteration=log.iteration, initial_env_steps=log.env_steps)
    for iteration, returns in ((1, list(range(101))), (2, [])):
        record = CollectorReport(
            returns,
            [10] * len(returns),
            2,
            5,
            CollectedMetrics(gauges={"height": 0.4}),
            {"alive": 0.75},
            TimingReport(roots=(TimingScope("collector", iteration * 0.1, 1),)),
        )
        values = metric_values({"loss": float(iteration), "new_metric": 0.5}, record, queue_depth=3)
        output.record_timings(timing_report(record, StageTimings(iteration * 0.01, 0.02, 0.005, 0.03, 0.01, 0.06)))
        output.record_episodes(returns, [10] * len(returns))
        output.record(values)
        output.record(
            env_metric_values(
                CollectedMetrics(
                    gauges={f"env/{name}": value for name, value in record.env_metrics.gauges.items()},
                    episodes=record.env_metrics.episodes,
                )
            )
        )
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
    assert values["timing/collector"] == pytest.approx(0.15)
    assert values["timing/learner"] == pytest.approx(0.06)
    assert values["timing/learner/ingest"] == pytest.approx(0.015)
    collector, learner = frames[-1].timings
    assert collector.name == "collector"
    assert learner.name == "learner"
    session.close()


def test_timing_report_preserves_collector_tree_and_includes_learner_wait() -> None:
    collector_root = TimingScope(
        "collector", 0.3, 1, (TimingScope("rollout", 0.2, 1, (TimingScope("step", 0.12, 24),)),)
    )
    record = CollectorReport([], [], 0, 0, CollectedMetrics(), {}, TimingReport(roots=(collector_root,)))
    report = timing_report(record, StageTimings(0.01, 0.02, 0.005, 0.03, 0.06, 0.1))
    assert report.roots[0] is collector_root
    learner = report.roots[1]
    assert learner == TimingScope(
        "learner",
        0.1,
        1,
        (
            TimingScope("wait", 0.06, 1),
            TimingScope("ingest", 0.01, 1),
            TimingScope("update", 0.03, 1, (TimingScope("optimize", 0.02, 1), TimingScope("weight_publish", 0.005, 1))),
        ),
    )
    assert sum(child.total_s for child in learner.children) == pytest.approx(learner.total_s)


def test_observation_mapping_owns_values_without_extra_state() -> None:
    metrics = {"loss": 1.0}
    values = metric_values(metrics, CollectorReport([], [], 0, 0, CollectedMetrics(), {}), queue_depth=0)
    metrics["loss"] = 9.0
    assert values["train/loss"] == 1.0
    assert "episode/recent_return_mean" not in values
    assert not any(key.startswith("timing/") for key in values)
