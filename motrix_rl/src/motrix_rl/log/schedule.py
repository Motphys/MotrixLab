# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Iteration-aligned logging cadence for sequential and asynchronously observed counters."""


class IterationLogSchedule:
    """Emit once when crossing a boundary; never replay skipped intervals.

    ``initial_iteration`` is the resume baseline. Nonpositive intervals mean one
    boundary per iteration. Check with ``due`` and advance only after output succeeds.
    """

    def __init__(self, interval: int, *, initial_iteration: int = 0) -> None:
        self._interval = max(interval, 1)
        self._next_iteration = (initial_iteration // self._interval + 1) * self._interval

    def due(self, iteration: int) -> bool:
        return iteration >= self._next_iteration

    def mark_logged(self, iteration: int) -> None:
        self._next_iteration = (iteration // self._interval + 1) * self._interval
