# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from typing import Literal

import pytest
from rich.console import Console

from motrix_rl.console.metric_panel import MetricsPanel
from motrix_rl.console.panel import (
    EpisodeSummary,
    ThroughputSummary,
    TimingView,
    TrainingPanelSession,
    format_training_panel,
    render_training_panel,
)
from motrix_rl.log.accumulator import MetricAccumulator
from motrix_rl.system_metrics import SystemStats


@pytest.fixture
def panel(monkeypatch: pytest.MonkeyPatch) -> Iterator[MetricsPanel]:
    class Sampler:
        def sample(self) -> SystemStats:
            return SystemStats(None, None, None, None, None)

    monkeypatch.setattr("motrix_rl.console.metric_panel.SystemSampler", Sampler)
    session = TrainingPanelSession(interval_seconds=100.0)
    phase = session.metrics_panel(
        total_iterations=100,
        initial_iteration=0,
        initial_env_steps=0,
        reductions={"train/loss": "mean"},
    )
    yield phase
    session.close()


def test_metric_prefixes_and_unknown_groups_remain_visible(panel: MetricsPanel) -> None:
    panel.record(
        {
            "train/loss": 2.0,
            "env/speed": 3.0,
            "reward/alive": 1.0,
            "collector/lag": 4.0,
            "learner/updates": 5.0,
            "learner/buffer_size": 50.0,
            "learner/buffer_capacity": 100.0,
            "learner/learn_percent": 40.0,
            "async/ratio": 6.0,
            "episode/recent_return_mean": 10.0,
            "episode/recent_length_mean": 20.0,
            "learner/replay_warming": 1.0,
            "custom/score": 42.0,
            "sys/custom": 9.0,
            "unprefixed": 8.0,
        }
    )
    panel.flush()
    stats = panel._latest
    assert stats is not None
    assert stats.metrics["train/loss"] == 2.0
    assert stats.metrics["env/speed"] == 3.0
    assert stats.metrics["reward/alive"] == 1.0
    assert stats.metrics["collector/lag"] == 4.0
    assert stats.buffer_size == 50.0
    assert stats.buffer_capacity == 100.0
    assert stats.learn_percent == 40.0
    assert stats.mean_return == 10.0
    assert stats.mean_episode_length == 20.0
    assert stats.warming
    assert stats.metrics["custom/score"] == 42.0
    assert stats.metrics["sys/custom"] == 9.0
    assert stats.metrics["unprefixed"] == 8.0
    assert "custom" in format_training_panel(stats)
    assert "score 42" in format_training_panel(stats)
    console = Console(record=True, width=160)
    console.print(render_training_panel(stats))
    rendered = console.export_text()
    assert "custom" in rendered and "score" in rendered


def test_panel_mean_window_is_independent_and_keeps_latest_values(panel: MetricsPanel) -> None:
    other = MetricAccumulator({"train/loss": "mean"})
    for value in (1.0, 3.0):
        panel.record({"train/loss": value})
        other.record({"train/loss": value})
    assert other.snapshot() == {"train/loss": 2.0}
    other.clear()
    panel.record({"train/loss": [5.0, 7.0], "env/speed": 4.0})
    panel.flush()
    assert panel._latest.metrics["train/loss"] == 4.0
    panel.record({"train/loss": [10.0, 14.0]})
    panel.flush()  # Not due: the new window must not be drained.
    assert panel._latest.metrics["train/loss"] == 4.0
    panel.record({"train/loss": 18.0})
    panel.flush(force=True)
    assert panel._latest.metrics["train/loss"] == 14.0
    assert panel._latest.metrics["env/speed"] == 4.0
    assert "env/missing" not in panel._latest.metrics
    panel.flush(force=True)
    assert panel._latest.metrics["train/loss"] == 14.0


def test_progress_and_rates_start_from_resume_baseline(panel: MetricsPanel, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    panel = panel._session.metrics_panel(total_iterations=100, initial_iteration=40, initial_env_steps=10000)
    now[0] = 102.0
    panel.advance(iterations=2, env_steps=200)
    panel.record({"throughput/env_steps_per_s": 75.0, "throughput/iterations_per_s": 0.75})
    panel.flush(force=True)
    stats = panel._latest
    assert stats.iteration == 42
    assert stats.initial_iteration == 40
    assert stats.total_iterations == 100
    assert stats.elapsed_seconds == 2.0
    # Summary rates are observations, not a second calculation from progress.
    assert stats.steps_per_second == 75.0
    assert stats.iterations_per_second == 0.75
    assert stats.mean_return is None
    assert stats.mean_episode_length is None


def test_timing_paths_use_explicit_parent_durations(panel: MetricsPanel) -> None:
    panel.record(
        {
            "timing/collector": 0.5,
            "timing/collector/env_step": 0.2,
            "timing/collector/env_step/physics": 0.1,
            "timing/learner": 0.4,
            "timing/learner/update/critic": 0.3,
        }
    )
    panel.flush()
    collector, learner = panel._latest.timings
    assert collector.name == "collector"
    assert collector.duration_ms == 500.0
    assert collector.children[0].name == "env_step"
    assert collector.children[0].duration_ms == 200.0
    assert collector.children[0].children[0].duration_ms == 100.0
    assert learner.duration_ms == 400.0
    # Concurrent collector/learner roots do not define a serial percentage.
    assert panel._latest.learn_percent == 0.0
    assert learner.children[0].duration_ms is None
    assert learner.children[0].children[0].duration_ms == 300.0


def test_timing_scope_names_are_literal_and_values_are_seconds(panel: MetricsPanel) -> None:
    panel.record({"timing/collector": 0.5, "timing/collector/total": 0.2, "timing/collector/parse_s": 0.01})
    stats = panel.snapshot()
    collector = stats.timings[0]
    assert collector.duration_ms == 500.0
    assert [(child.name, child.duration_ms) for child in collector.children] == [
        ("total", 200.0),
        ("parse_s", 10.0),
    ]
    assert stats.metrics["timing/collector/parse_s"] == 0.01


@pytest.mark.parametrize("flush_between", [False, True], ids=["same-window", "across-frames"])
@pytest.mark.parametrize("reduction", ["last", "mean"])
def test_complete_timing_report_replaces_only_its_root(
    panel: MetricsPanel, flush_between: bool, reduction: Literal["last", "mean"]
) -> None:
    panel = panel._session.metrics_panel(
        total_iterations=100,
        initial_iteration=0,
        initial_env_steps=0,
        reductions={
            "timing/learner": reduction,
            "timing/learner/update": reduction,
            "timing/learner/removed": reduction,
        },
    )
    panel.record(
        {
            "timing/collector": 0.5,
            "timing/collector/env_step": 0.2,
            "timing/learner": 0.1,
            "timing/learner/update": 0.04,
            "timing/learner/removed": 0.02,
            "timing/learner/removed_count": 2.0,
        }
    )
    if flush_between:
        panel.flush(force=True)
    panel.record({"timing/learner": 0.3, "timing/learner/update": 0.08})
    panel.flush(force=True)
    stats = panel._latest
    collector, learner = stats.timings
    assert collector.duration_ms == 500.0
    assert collector.children[0].duration_ms == 200.0
    assert [child.name for child in learner.children] == ["update"]
    assert "timing/learner/removed_count" not in stats.metrics
    mean_window = reduction == "mean" and not flush_between
    assert learner.duration_ms == pytest.approx(200.0 if mean_window else 300.0)
    assert learner.children[0].duration_ms == pytest.approx(60.0 if mean_window else 80.0)

    # Reports without a new total do not invalidate any existing timing root.
    panel.record({"train/loss": 4.0})
    panel.flush(force=True)
    assert panel._latest.timings == stats.timings
    panel.record({"timing/learner/wait": 0.01})
    panel.flush(force=True)
    retained_learner = panel._latest.timings[1]
    assert retained_learner.duration_ms == learner.duration_ms
    assert retained_learner.children[0] == learner.children[0]
    assert retained_learner.children[1].name == "wait"
    assert retained_learner.children[1].duration_ms == 10.0
    panel.record({"timing/collector": 0.6})
    panel.flush(force=True)
    collector, final_learner = panel._latest.timings
    assert collector.duration_ms == 600.0
    assert collector.children == ()
    assert final_learner == retained_learner


def test_timing_mean_retains_all_samples_for_surviving_keys(panel: MetricsPanel) -> None:
    panel = panel._session.metrics_panel(
        total_iterations=100,
        initial_iteration=0,
        initial_env_steps=0,
        reductions={"timing/learner": "mean", "timing/learner/update": "mean"},
    )
    panel.record({"timing/learner": [0.1, 0.2], "timing/learner/update": [0.01, 0.02]})
    panel.record({"timing/learner": [0.3], "timing/learner/update": [0.03]})
    panel.flush(force=True)
    learner = panel._latest.timings[0]
    assert learner.duration_ms == pytest.approx(200.0)
    assert learner.children[0].duration_ms == pytest.approx(20.0)


@pytest.mark.parametrize("single_learner", [False, True])
def test_learner_overview_uses_concurrent_worker_mean(panel: MetricsPanel, single_learner: bool) -> None:
    values = {
        "timing/learner[0]": 0.1,
        "timing/learner[1]": 0.2,
        "timing/learner[2]": float("nan"),
        "timing/learner[3]": float("inf"),
        "timing/learner[4]": -0.1,
        "timing/learner[0]/update": 0.05,
    }
    if single_learner:
        values["timing/learner"] = 0.4
    panel.record(values)
    panel.flush(force=True)
    assert panel._latest.learn_ms == pytest.approx(400.0 if single_learner else 150.0)


def test_replaced_metrics_phase_ignores_events_and_sampling(panel: MetricsPanel, monkeypatch, capsys) -> None:
    panel.record({"train/loss": 2.0})
    panel.flush()
    previous = panel._latest
    session = panel._session
    active = session.metrics_panel(total_iterations=10)
    monkeypatch.setattr(panel._system, "sample", lambda: pytest.fail("retired phase sampled hardware"))
    capsys.readouterr()
    panel.record({"train/loss": 9.0})
    panel.advance(iterations=3, env_steps=12)
    panel.start(now=0.0)
    panel.event("checkpoint_saved", iteration=0, data={"path": "retired.pt"})
    panel.flush(force=True)
    assert not panel.due()
    assert panel.snapshot() is previous
    assert panel.iteration == 0
    assert panel.env_steps == 0
    assert capsys.readouterr().out == ""
    active.record({"train/loss": 4.0})
    active.advance(env_steps=5)
    session.close()
    assert active._latest.metrics["train/loss"] == 4.0
    assert active._latest.iteration == 1
    assert active.env_steps == 5


def test_close_flushes_pending_window_once(panel: MetricsPanel, monkeypatch) -> None:
    rendered = []
    session = panel._session
    monkeypatch.setattr(session, "_draw", rendered.append)
    panel.record({"train/loss": 2.0})
    panel.flush()
    panel.record({"train/loss": [4.0, 8.0]})
    panel.advance(env_steps=20)
    panel.event("checkpoint_saved", iteration=0, data={"path": "latest.pt"})
    session.close()
    session.close()
    assert len(rendered) == 3  # initial, checkpoint annotation, final pending window
    assert rendered[-1].metrics == {"train/loss": 6.0}
    assert rendered[-1].checkpoint_path == "latest.pt"
    assert rendered[-1].iteration == 1
    panel.record({"train/loss": 100.0})
    panel.advance(env_steps=100)
    assert panel.iteration == 1
    assert panel.env_steps == 20
    assert not panel.due()


def test_phase_default_reduction_is_used(panel: MetricsPanel) -> None:
    phase = panel._session.metrics_panel(total_iterations=10, default_reduction="mean")
    phase.record({"custom/value": [2.0, 4.0]})
    phase.flush()
    assert phase._latest.metrics == {"custom/value": 3.0}


@pytest.mark.parametrize(
    "summary",
    [ThroughputSummary(), ThroughputSummary(env_steps_key="custom/steps", iterations_key="custom/iters"), None],
    ids=["canonical", "custom", "disabled"],
)
def test_throughput_summary_projects_only_configured_observations(
    panel: MetricsPanel, summary: ThroughputSummary | None
) -> None:
    phase = panel._session.metrics_panel(total_iterations=100, throughput_summary=summary)
    metrics = {
        "throughput/env_steps_per_s": 123.0,
        "throughput/iterations_per_s": 4.0,
        "throughput/extra": 5.0,
        "custom/steps": 456.0,
        "custom/iters": 7.0,
        "custom/extra": 8.0,
    }
    phase.record(metrics)
    phase.advance(env_steps=999)
    stats = phase.snapshot()
    assert stats.metrics == metrics
    assert stats.show_throughput is (summary is not None)
    if summary is None:
        assert stats.steps_per_second is None
        assert stats.iterations_per_second is None
        assert stats.overview_hidden_metrics == frozenset()
    else:
        assert stats.steps_per_second == metrics[summary.env_steps_key]
        assert stats.iterations_per_second == metrics[summary.iterations_key]
        assert stats.overview_hidden_metrics == frozenset((summary.env_steps_key, summary.iterations_key))


@pytest.mark.parametrize(
    "summary",
    [EpisodeSummary(), EpisodeSummary(return_key="custom/return", length_key="custom/length"), None],
    ids=["canonical", "custom", "disabled"],
)
@pytest.mark.parametrize("rich", [False, True])
def test_episode_summary_projects_only_configured_observations(
    panel: MetricsPanel, summary: EpisodeSummary | None, rich: bool
) -> None:
    phase = panel._session.metrics_panel(total_iterations=100, episode_summary=summary)
    metrics = {
        "episode/recent_return_mean": 12.0,
        "episode/recent_length_mean": 34.0,
        "episode/recent_return_mean/nested": 56.0,
        "episode/extra": 78.0,
        "custom/return": 90.0,
        "custom/length": 123.0,
    }
    phase.record(metrics)
    stats = phase.snapshot()
    assert stats.metrics == metrics
    assert stats.show_episode_summary is (summary is not None)
    if summary is None:
        assert stats.mean_return is None
        assert stats.mean_episode_length is None
        assert stats.overview_hidden_metrics == frozenset()
    else:
        assert stats.mean_return == metrics[summary.return_key]
        assert stats.mean_episode_length == metrics[summary.length_key]
        assert stats.overview_hidden_metrics == frozenset((summary.return_key, summary.length_key))
    if rich:
        console = Console(record=True, width=200)
        console.print(render_training_panel(stats))
        text = console.export_text()
        assert ("Episode stats" in text) is (summary is not None)
    else:
        text = format_training_panel(stats)
        assert ("rollout" in text) is (summary is not None)
    assert "recent_return_mean/nested" in text
    assert "extra" in text
    for key in metrics:
        if key not in stats.overview_hidden_metrics:
            assert key.partition("/")[2] in text
    # The canonical labels cannot leak from the summary into ordinary rows.
    if summary == EpisodeSummary():
        assert "recent_length_mean" not in text
    assert stats.metrics == metrics


def test_missing_episode_observations_hide_only_present_exact_keys(panel: MetricsPanel) -> None:
    panel.record({"episode/extra": 3.0})
    stats = panel.snapshot()
    assert stats.mean_return is None
    assert stats.mean_episode_length is None
    assert stats.show_episode_summary
    assert stats.overview_hidden_metrics == frozenset()
    panel.record({"episode/recent_return_mean": 0.0})
    stats = panel.snapshot()
    assert stats.mean_return == 0.0
    assert stats.mean_episode_length is None
    assert stats.overview_hidden_metrics == frozenset(("episode/recent_return_mean",))


def test_missing_throughput_observations_keep_summary_measuring_and_other_metrics(panel: MetricsPanel) -> None:
    panel.advance(iterations=10, env_steps=1000)
    panel.record({"throughput/extra": 3.0, "custom/score": 4.0})
    stats = panel.snapshot()
    assert stats.steps_per_second is None
    assert stats.iterations_per_second is None
    assert stats.show_throughput
    assert stats.overview_hidden_metrics == frozenset()
    rendered = format_training_panel(stats)
    assert "measuring…" in rendered
    assert "extra 3.000" in rendered
    assert "score 4.000" in rendered
    panel.record({"throughput/iterations_per_s": 0.0})
    stats = panel.snapshot()
    assert stats.iterations_per_second == 0.0
    assert stats.overview_hidden_metrics == frozenset(("throughput/iterations_per_s",))


@pytest.mark.parametrize("overview", [False, True])
def test_explicit_timing_route_converts_seconds_and_preserves_metric_keys(overview):
    session = TrainingPanelSession(interval_seconds=0)
    phase = session.metrics_panel(total_iterations=10, timing_view=TimingView(overview=overview))
    phase.record({"timing/learner": 0.5, "timing/learner/update": 0.4, "collector/queue_depth": 3.0, "train/loss": 1.0})
    stats = phase.snapshot()
    assert stats.metrics["timing/learner/update"] == 0.4
    assert ("timing/learner/update" in stats.overview_hidden_metrics) == (not overview)
    assert stats.timings[0].duration_ms == 500.0
    assert stats.timings[0].children[0].duration_ms == 400.0
    console = Console(record=True, width=160)
    console.print(render_training_panel(stats))
    text = console.export_text()
    assert ("learner/update" in text) == overview
    console.print(render_training_panel(stats, view="timing"))
    text = console.export_text()
    assert "update" in text
    assert "queue_depth" in format_training_panel(stats)
    session.close()


def test_custom_timing_namespace_is_routed_without_hiding_other_prefixes():
    session = TrainingPanelSession(interval_seconds=0)
    phase = session.metrics_panel(total_iterations=2, timing_view=TimingView(prefix="profile/"))
    phase.record({"profile/collector": 0.2, "profile/collector/env": 0.1, "timing/custom": 2.0})
    stats = phase.snapshot()
    assert stats.collect_ms == 200.0
    assert stats.timings[0].children[0].name == "env"
    assert "profile/collector/env" in stats.overview_hidden_metrics
    assert "timing/custom" not in stats.overview_hidden_metrics
    session.close()
