# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Structural contract for independently scheduled training metric outputs."""

from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from motrix_env_core.rl.metrics import MetricSummary
from motrix_rl.log.timing import TimingReport


class MetricsSink(Protocol):
    """A borrowed output with its own aggregation/cadence and no implicit ownership transfer.

    Construct sinks with the same resume baseline as TrainingMetrics. Implement
    event/start explicitly (a no-op is valid); output-specific close is owned by
    the creator, not the dispatcher. record inputs may be retained read-only.
    """

    def record(self, metrics: Mapping[str, float | Iterable[float] | MetricSummary]) -> None: ...

    def record_timings(self, report: TimingReport) -> None: ...

    def advance(self, *, iterations: int = 1, env_steps: int) -> None: ...

    def flush(self, *, force: bool = False) -> None: ...

    def event(self, name: str, *, iteration: int, data: Mapping[str, Any]) -> None: ...

    def start(self, *, now: float) -> None: ...
