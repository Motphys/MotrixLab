# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator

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
from motrix_rl.log.timing import TimingReport, TimingScope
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


def test_timing_tree_normalizes_every_scope_by_root_calls(panel: MetricsPanel) -> None:
    panel.record_timings(
        TimingReport(
            (
                TimingScope(
                    "collector",
                    0.4,
                    2,
                    (
                        TimingScope(
                            "rollout", 0.3, 2, (TimingScope("step", 0.24, 48, (TimingScope("physics", 0.12, 48),)),)
                        ),
                    ),
                ),
            )
        )
    )
    panel.flush()
    collector = panel._latest.timings[0]
    assert collector.duration_ms == 200.0
    assert collector.calls == 1.0
    step = collector.children[0].children[0]
    assert step.duration_ms == 120.0
    assert step.calls == 24.0
    physics = step.children[0]
    assert physics.duration_ms == 60.0
    text = format_training_panel(panel._latest)
    assert "30%" in text
    assert "50%" not in text


def test_timing_scope_names_are_literal_and_scalars_do_not_create_trees(panel: MetricsPanel) -> None:
    panel.record({"timing/not_a_report": 4.0})
    panel.record_timings(
        TimingReport(
            (
                TimingScope(
                    "collector",
                    0.5,
                    1,
                    (
                        TimingScope("total", 0.2, 2),
                        TimingScope("parse_s", 0.01, 1),
                    ),
                ),
            )
        )
    )
    stats = panel.snapshot()
    assert stats.metrics["timing/not_a_report"] == 4.0
    assert [(c.name, c.duration_ms, c.calls) for c in stats.timings[0].children] == [
        ("total", 200.0, 2.0),
        ("parse_s", 10.0, 1.0),
    ]


def test_timing_window_accumulates_conditional_calls_and_replaces_last_window(panel: MetricsPanel) -> None:
    panel.record_timings(TimingReport((TimingScope("collector", 0.2, 1, (TimingScope("reset", 0.04, 1),)),)))
    panel.record_timings(TimingReport((TimingScope("collector", 0.6, 3),)))
    panel.flush(force=True)
    root = panel._latest.timings[0]
    assert root.duration_ms == pytest.approx(200.0)
    assert root.children[0].duration_ms == pytest.approx(10.0)
    assert root.children[0].calls == 0.25
    panel.record({"train/loss": 4.0})
    panel.flush(force=True)
    assert panel._latest.timings[0] == root
    panel.record_timings(TimingReport((TimingScope("collector", 0.1, 1),)))
    panel.flush(force=True)
    assert panel._latest.timings[0].duration_ms == 100.0
    assert panel._latest.timings[0].children == ()


def test_concurrent_roots_keep_independent_denominators(panel: MetricsPanel) -> None:
    panel.record_timings(
        TimingReport(
            (
                TimingScope("learner[0]", 0.2, 2),
                TimingScope("learner[1]", 0.6, 3),
            )
        )
    )
    panel.flush(force=True)
    assert [root.duration_ms for root in panel._latest.timings] == pytest.approx([100.0, 200.0])
    assert [root.calls for root in panel._latest.timings] == [1.0, 1.0]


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
def test_structured_timing_view_preserves_scalars_and_shows_columns(overview):
    session = TrainingPanelSession(interval_seconds=0)
    phase = session.metrics_panel(total_iterations=10, timing_view=TimingView(overview=overview))
    phase.record({"collector/queue_depth": 3.0, "train/loss": 1.0})
    phase.record_timings(TimingReport((TimingScope("learner", 0.5, 1, (TimingScope("update", 0.4, 1),)),)))
    stats = phase.snapshot()
    assert stats.metrics == {"collector/queue_depth": 3.0, "train/loss": 1.0}
    assert stats.timings[0].children[0].duration_ms == 400.0
    console = Console(record=True, width=160)
    console.print(render_training_panel(stats, view="timing"))
    text = console.export_text()
    assert all(label in text for label in ("Scope", "Time (ms)", "Share", "Calls", "update"))
    assert "queue_depth" in format_training_panel(stats)
    console = Console(record=True, width=160)
    console.print(render_training_panel(stats))
    overview_text = console.export_text()
    assert "queue_depth" in overview_text
    assert ("Scope" in overview_text) == overview
    session.close()
