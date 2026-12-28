# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Transfer profiler windows without losing totals, counts or scope structure."""

from motrix_env_core.perf import Perf, PerfNode
from motrix_rl.log.timing import TimingScope


def timing_scope_from_perf(node: PerfNode) -> TimingScope:
    return TimingScope(
        node.name,
        node.total_ns / 1e9,
        node.count,
        tuple(timing_scope_from_perf(child) for child in node.children),
    )


class PerfTimingWindow:
    """Exclusive consumer of a borrowed profiler, restoring its enabled state."""

    def __init__(self, perf: Perf, *, root: str = "step", parent: str = "env_step") -> None:
        self._perf = perf
        self._root = root
        self.parent = parent
        self._was_enabled = perf.enabled
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._perf.reset()
        self._perf.enable()
        self._started = True

    def snapshot(self) -> tuple[TimingScope, ...]:
        if not self._started:
            return ()
        roots = self._perf.snapshot()
        children = next((node.children for node in roots if node.name == self._root), ())
        result = tuple(timing_scope_from_perf(child) for child in children)
        self._perf.reset()
        return result

    def close(self) -> None:
        if not self._started:
            return
        if self._was_enabled:
            self._perf.enable()
        else:
            self._perf.disable()
        self._started = False
