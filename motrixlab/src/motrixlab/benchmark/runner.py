# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Perf scope profiling for benchmark cases, without CLI dependencies."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from motrix_env_core.perf import Perf, PerfNode


@dataclass(frozen=True, slots=True)
class ProfileResult:
    elapsed_seconds: float
    synchronize_seconds: float
    root: PerfNode


def _profile_calls(
    perf: Perf,
    function: Callable[[], object],
    count: int,
    root_name: str,
    *,
    synchronize: Callable[[], object] | None = None,
) -> ProfileResult:
    was_enabled = perf.enabled
    perf.reset()
    if not was_enabled:
        perf.enable()
    started = time.perf_counter()
    synchronize_seconds = 0.0
    try:
        for _ in range(count):
            function()
            if synchronize is not None:
                tick = time.perf_counter()
                synchronize()
                synchronize_seconds += time.perf_counter() - tick
    finally:
        elapsed_seconds = time.perf_counter() - started
        if not was_enabled:
            perf.disable()
    roots = {root.name: root for root in perf.snapshot()}
    try:
        root = roots[root_name]
    except KeyError as error:
        raise RuntimeError(f"Perf did not record expected root scope {root_name!r}.") from error
    return ProfileResult(elapsed_seconds=elapsed_seconds, synchronize_seconds=synchronize_seconds, root=root)


def print_profile_tree(root: PerfNode, *, min_share: float = 0.5) -> None:
    """Print the aggregate Perf scope tree for a measured benchmark case.

    Only scopes taking at least ``min_share`` percent of the root scope are
    printed; a pruned node drops its whole subtree, whose shares cannot
    exceed the parent's.
    """
    if root.count <= 0:
        print("(no recorded calls)")
        return

    def mean_ms(node: PerfNode) -> float:
        return node.total_ns / root.count / 1e6

    def share(node: PerfNode) -> float:
        return 0.0 if root.total_ns <= 0 else node.total_ns / root.total_ns * 100

    rows: list[tuple[str, float, float, float]] = []

    def walk(node: PerfNode, prefix: str, indent: str) -> None:
        if prefix and share(node) < min_share:
            return
        rows.append((f"{prefix}{node.name}", mean_ms(node), share(node), node.count / root.count))
        visible = [child for child in node.children if share(child) >= min_share]
        for child in visible:
            last = child is visible[-1]
            connector = "└─ " if last else "├─ "
            walk(child, f"{indent}{connector}", f"{indent}{'   ' if last else '│  '}")

    walk(root, "", "")
    scope_width = max(len(row[0]) for row in rows)
    print("Perf values are aggregate means over measured root calls, not per-call medians.")
    print(f"{'scope':<{scope_width}}  {'mean ms':>10}  {'share':>8}  {'calls/root':>10}")
    for scope, mean, percent, calls in rows:
        print(f"{scope:<{scope_width}}  {mean:>10.3f}  {percent:>7.1f}%  {calls:>10.2f}")
