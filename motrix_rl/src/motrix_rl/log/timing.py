# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Structured inclusive timing totals shared by independently drained outputs."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TimingScope:
    """A scope's accumulated seconds and calls within one complete root report."""

    name: str
    total_s: float
    calls: int
    children: tuple["TimingScope", ...] = ()


@dataclass(frozen=True)
class TimingReport:
    roots: tuple[TimingScope, ...] = ()


@dataclass
class _ScopeTotals:
    total_s: float = 0.0
    calls: int = 0
    children: dict[str, "_ScopeTotals"] = field(default_factory=dict)

    def record(self, scope: TimingScope) -> None:
        self.total_s += scope.total_s
        self.calls += scope.calls
        for child in scope.children:
            self.children.setdefault(child.name, _ScopeTotals()).record(child)

    def snapshot(self, name: str) -> TimingScope:
        return TimingScope(
            name,
            self.total_s,
            self.calls,
            tuple(child.snapshot(child_name) for child_name, child in self.children.items()),
        )


class TimingWindow:
    """Sum complete root reports in first-seen sibling order.

    Missing children contribute zero to a subsequent report, while their earlier
    contributions remain in this window. Roots have independent call counts;
    snapshots retain totals so consumers can choose root or per-scope averages.
    """

    def __init__(self) -> None:
        self._roots: dict[str, _ScopeTotals] = {}

    def record(self, report: TimingReport) -> None:
        for root in report.roots:
            self._roots.setdefault(root.name, _ScopeTotals()).record(root)

    def snapshot(self) -> TimingReport:
        return TimingReport(tuple(root.snapshot(name) for name, root in self._roots.items()))

    def clear(self) -> None:
        self._roots.clear()

    def __bool__(self) -> bool:
        return bool(self._roots)


def timing_scalars(report: TimingReport) -> dict[str, float]:
    """Log root and immediate-stage durations in seconds per root call.

    Detailed descendants and invocation counts remain in the structured report
    for the timing panel, rather than expanding the persisted scalar namespace.
    """
    values: dict[str, float] = {}
    for root in report.roots:
        if root.calls <= 0:
            continue
        values[f"timing/{root.name}"] = root.total_s / root.calls
        for child in root.children:
            values[f"timing/{root.name}/{child.name}"] = child.total_s / root.calls
    return values
