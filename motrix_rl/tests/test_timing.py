# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_env_core.perf import Perf
from motrix_rl.log.collector_stats import CollectorStatsTracker
from motrix_rl.log.perf_timing import PerfTimingWindow
from motrix_rl.log.timing import TimingReport, TimingScope


@pytest.mark.parametrize("enabled", [False, True])
def test_perf_window_preserves_nested_scope_totals_and_restores_state(enabled) -> None:
    perf = Perf(enabled=enabled, clock=iter((0, 1_000_000, 2_000_000, 4_000_000, 6_000_000, 9_000_000)).__next__)
    window = PerfTimingWindow(perf)
    window.start()
    with perf.scope("step"):
        with perf.scope("physics"):
            with perf.scope("read"):
                pass
    assert window.snapshot() == (TimingScope("physics", 0.005, 1, (TimingScope("read", 0.002, 1),)),)
    assert perf.snapshot() == () and perf.enabled
    assert window.snapshot() == ()
    window.close()
    assert perf.enabled == enabled
    window.close()


def test_perf_tracker_keeps_wall_parent_and_raw_repeated_conditional_counts() -> None:
    now = [0]
    perf = Perf(clock=lambda: now[0])
    window = PerfTimingWindow(perf)
    tracker = CollectorStatsTracker(0, num_envs=1, device=torch.device("cpu"), perf_window=window)
    window.start()
    for step in range(2):
        with perf.scope("step"):
            for _ in range(2):
                with perf.scope("physics.solve"):
                    now[0] += 1_000_000
            if step == 0:
                with perf.scope("reset"):
                    now[0] += 2_000_000
        tracker.record_timings(
            TimingReport((TimingScope("collector", 0.010, 1, (TimingScope("env_step", 0.008, 1),)),))
        )
    snapshot = tracker.snapshot()
    assert snapshot.timings == TimingReport(
        (
            TimingScope(
                "collector",
                0.020,
                2,
                (
                    TimingScope(
                        "env_step",
                        0.016,
                        2,
                        (
                            TimingScope("physics.solve", 0.004, 4),
                            TimingScope("reset", 0.002, 1),
                        ),
                    ),
                ),
            ),
        )
    )
    assert tracker.snapshot().timings == TimingReport()
    window.close()
