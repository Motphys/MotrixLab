# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest

from motrix_env_core.perf import Perf
from motrix_rl.log.perf_timing import PerfTimingWindow
from motrix_rl.log.timing import TimingScope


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
