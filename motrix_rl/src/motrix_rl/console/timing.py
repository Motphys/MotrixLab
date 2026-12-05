# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build console timing scopes and project their durations into canonical metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from motrix_env_core.perf import Perf, PerfNode
from motrix_rl.console.panel import TimingNode


@dataclass
class _TimingBranch:
    duration_ms: float | None = None
    children: dict[str, _TimingBranch] = field(default_factory=dict)

    def to_node(self, name: str) -> TimingNode:
        return TimingNode(
            name,
            self.duration_ms,
            tuple(child.to_node(child_name) for child_name, child in self.children.items()),
        )


def timing_nodes_from_paths(values: Mapping[str, float]) -> tuple[TimingNode, ...]:
    """Build scopes in first-seen path-segment order from millisecond values.

    Only an explicit path supplies its node's duration; implicit parent scopes
    have duration None, never a sum inferred from their children.
    """
    root = _TimingBranch()
    for path, duration_ms in values.items():
        branch = root
        for name in path.split("."):
            if name not in branch.children:
                branch.children[name] = _TimingBranch()
            branch = branch.children[name]
        branch.duration_ms = duration_ms
    return tuple(child.to_node(name) for name, child in root.children.items())


def timing_metrics(nodes: Sequence[TimingNode], *, prefix: str) -> dict[str, float]:
    """Project explicit millisecond durations into slash-separated seconds metrics.

    Every timed node emits ``prefix/name`` in seconds, including parents with children.
    Organizational nodes retain their path without emitting a duration. Names
    are literal path segments (dots are preserved), and ``total`` is ordinary;
    callers supply any root total metric themselves.
    """
    metrics: dict[str, float] = {}
    for node in nodes:
        path = f"{prefix}/{node.name}"
        if node.duration_ms is not None:
            metrics[path] = node.duration_ms / 1000.0
        metrics.update(timing_metrics(node.children, prefix=path))
    return metrics


def timing_node_from_perf(node: PerfNode) -> TimingNode:
    """Preserve every profiler scope and its own per-call mean, converting ns to ms."""
    return TimingNode(node.name, node.mean_ns / 1e6, tuple(timing_node_from_perf(child) for child in node.children))


class PerfTimingWindow:
    """Exclusive consumer of a borrowed Perf's reporting window.

    start clears pre-window samples and enables profiling; snapshot consumes
    completed scopes and resets the profiler. close restores the original
    enabled state, never closes the environment. No other consumer may reset
    this profiler while the window owns it. Operations require inactive scopes.
    """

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

    def snapshot(self) -> tuple[TimingNode, ...]:
        if not self._started:
            return ()
        roots = self._perf.snapshot()
        children = next((node.children for node in roots if node.name == self._root), ())
        result = tuple(timing_node_from_perf(child) for child in children)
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
