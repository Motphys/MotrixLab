# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest

from motrix_rl.log.live import MotrixLiveLogger
from motrix_rl.log.timing import TimingReport, TimingScope, TimingWindow, timing_scalars
from motrix_rl.log.training_logger import TrainingLogger


def test_window_sums_calls_and_conditional_scopes_without_averaging_averages() -> None:
    window = TimingWindow()
    window.record(TimingReport((TimingScope("collector", 0.4, 2, (TimingScope("step", 0.3, 6),)),)))
    first = window.snapshot()
    window.record(
        TimingReport(
            (
                TimingScope("collector", 0.2, 1, (TimingScope("reset", 0.02, 1), TimingScope("step", 0.1, 2))),
                TimingScope("learner", 0.1, 1),
            )
        )
    )
    window.record(TimingReport((TimingScope("collector", 0.2, 1),)))
    report = window.snapshot()
    collector, learner = report.roots
    assert collector.total_s == pytest.approx(0.8)
    assert collector.calls == 4
    assert [child.name for child in collector.children] == ["step", "reset"]
    assert collector.children[0].total_s == pytest.approx(0.4)
    assert collector.children[0].calls == 8
    assert learner == TimingScope("learner", 0.1, 1)
    assert first.roots[0].calls == 2  # Snapshots are detached immutable totals.
    assert timing_scalars(report) == pytest.approx(
        {
            "timing/collector": 0.2,
            "timing/collector/step": 0.1,
            "timing/collector/reset": 0.005,
            "timing/learner": 0.1,
        }
    )


def test_log_projection_keeps_only_root_and_direct_stage_durations() -> None:
    nested = TimingScope("physics", 0.12, 48)
    report = TimingReport(
        (
            TimingScope(
                "collector",
                0.4,
                2,
                (
                    TimingScope("rollout", 0.3, 2, (nested,)),
                    TimingScope("publish", 0.02, 2),
                ),
            ),
        )
    )
    assert timing_scalars(report) == {
        "timing/collector": 0.2,
        "timing/collector/rollout": 0.15,
        "timing/collector/publish": 0.01,
    }
    # Projection never truncates the report consumed by independent panel windows.
    assert report.roots[0].children[0].children == (nested,)
    assert nested.calls == 48


def test_independent_windows_and_clear_do_not_consume_reports() -> None:
    first, second = TimingWindow(), TimingWindow()
    report = TimingReport((TimingScope("collector", 0.2, 1),))
    first.record(report)
    second.record(report)
    first.clear()
    assert first.snapshot() == TimingReport()
    second.record(report)
    assert second.snapshot() == TimingReport((TimingScope("collector", 0.4, 2),))
    assert timing_scalars(TimingReport((TimingScope("idle", 0.0, 0),))) == {}


def test_logger_emits_timing_only_windows_in_seconds_and_does_not_replay(monkeypatch) -> None:
    emitted = []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(dict(values)))
    log = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=2)
    log.record_timings(TimingReport((TimingScope("collector", 0.4, 2, (TimingScope("total", 0.1, 1),)),)))
    log.advance(env_steps=8)
    log.flush()
    assert not emitted
    log.record_timings(TimingReport((TimingScope("collector", 0.2, 1),)))
    log.advance(env_steps=8)
    log.flush()
    assert emitted == [
        {
            "timing/collector": pytest.approx(0.2),
            "timing/collector/total": pytest.approx(0.1 / 3),
        }
    ]
    log.flush(force=True)
    assert len(emitted) == 1
    log.record({"train/loss": 2.0})
    log.flush(force=True)
    assert emitted[-1] == {"train/loss": 2.0}


def test_logger_retains_timing_window_when_emission_fails(monkeypatch) -> None:
    log = TrainingLogger("unused", MotrixLiveLogger.disabled())
    report = TimingReport((TimingScope("collector", 0.2, 1),))
    log.record_timings(report)

    def fail(self, values):
        raise RuntimeError("output failed")

    monkeypatch.setattr(TrainingLogger, "_emit", fail)
    with pytest.raises(RuntimeError, match="output failed"):
        log.flush(force=True)
    emitted = []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(dict(values)))
    log.flush(force=True)
    assert emitted == [{"timing/collector": 0.2}]
