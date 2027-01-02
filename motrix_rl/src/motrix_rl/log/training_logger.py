# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""The one interface a trainer logs its training metrics through.

``TrainingLogger`` puts TensorBoard and live metrics (``motrix.metrics/v1``,
see :mod:`motrix_rl.log.live`) behind one call per logging window, so a trainer
builds its scalars once and never talks to either output directly. See
``wiki/design/live-metrics.md``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from motrix_env_core.rl.metrics import MetricSummary
from motrix_rl.log.accumulator import MetricAccumulator, Reduction
from motrix_rl.log.live import MotrixLiveLogger
from motrix_rl.log.schedule import IterationLogSchedule
from motrix_rl.log.timing import TimingReport, TimingWindow, timing_scalars

logger = logging.getLogger(__name__)


class TrainingLogger:
    """Writes a trainer's scalars to TensorBoard and sends them, with its events, to live metrics.

    The TensorBoard writer under ``log_dir`` is opened on the first
    :meth:`flush` call, so a run that fails before logging anything leaves no
    event file. TensorBoard is optional: when it cannot be opened, scalars still
    go live. The live :class:`MotrixLiveLogger` belongs to the control plane, which
    reports the run state and closes it; :meth:`close` closes only TensorBoard.
    """

    def __init__(
        self,
        log_dir: str | Path,
        live: MotrixLiveLogger,
        *,
        interval: int = 1,
        initial_iteration: int = 0,
        initial_env_steps: int = 0,
        reductions: Mapping[str, Reduction] | None = None,
        default_reduction: Reduction = "last",
        live_only_prefixes: tuple[str, ...] = (),
    ) -> None:
        self._reductions = MappingProxyType(dict(reductions or {}))
        self._default_reduction = default_reduction
        self._live_only_prefixes = live_only_prefixes
        self._iteration = initial_iteration
        self._env_steps = initial_env_steps
        self._log_dir = Path(log_dir)
        self.live = live
        self._tensorboard: Any = None
        self._tensorboard_opened = False
        self._schedule = IterationLogSchedule(interval, initial_iteration=initial_iteration)
        self._metrics = MetricAccumulator(reductions, default_reduction)
        self._timings = TimingWindow()

    @property
    def reductions(self) -> Mapping[str, Reduction]:
        return self._reductions

    @property
    def default_reduction(self) -> Reduction:
        return self._default_reduction

    @property
    def iteration(self) -> int:
        return self._iteration

    @property
    def env_steps(self) -> int:
        return self._env_steps

    def advance(self, *, iterations: int = 1, env_steps: int) -> None:
        """Add completed progress, not absolute counters; zero deltas are valid.

        Async observers pass differences from their current logger context.
        This never writes metrics or advances the logging interval by itself.
        """
        if iterations < 0 or env_steps < 0:
            raise ValueError("Logger progress increments must be nonnegative")
        self._iteration += iterations
        self._env_steps += env_steps

    def record(self, metrics: Mapping[str, float | Iterable[float] | MetricSummary]) -> None:
        """Accumulate host samples and additive summaries for this output window.

        Ordinary samples follow the construction-time mean/last policy. Summaries
        retain total/count until output, independently of that policy. Empty
        iterables add nothing; keys absent from reductions use default_reduction.
        """
        self._metrics.record(metrics)

    def record_timings(self, report: TimingReport) -> None:
        """Accumulate structured totals independently of scalar reduction policy."""
        self._timings.record(report)

    def due(self) -> bool:
        """Query cadence without consuming it or requiring recorded metrics.

        Use before expensive device-to-host conversion; repeated queries are
        harmless. A flush without samples does not advance this boundary.
        """
        return self._schedule.due(self._iteration)

    def flush(self, *, force: bool = False) -> None:
        """Write recorded metrics if due, or force the final report.

        Only a successful dispatch clears samples and advances cadence. Partial
        backend output is not transactional: retry can duplicate earlier writes.
        """
        if (not self._metrics and not self._timings) or (not force and not self.due()):
            return
        values = self._metrics.snapshot() | timing_scalars(self._timings.snapshot())
        self._emit(values)
        self._metrics.clear()
        self._timings.clear()
        self._schedule.mark_logged(self._iteration)

    def _emit(self, values: Mapping[str, float]) -> None:
        tensorboard_values = {
            key: value for key, value in values.items() if not key.startswith(self._live_only_prefixes)
        }
        if tensorboard_values:
            tensorboard = self._open_tensorboard()
            if tensorboard is not None:
                for tag, value in tensorboard_values.items():
                    tensorboard.add_scalar(tag, value, self._iteration)
        if self.live.enabled:
            self.live.scalars(values, self._iteration, env_steps=self._env_steps)

    def start(self, *, now: float) -> None:
        """Start notification; iteration cadence does not depend on wall time."""

    def event(self, name: str, *, iteration: int, data: Mapping[str, Any]) -> None:
        """Report an explicit event position; events go live only."""
        self.live.event(name, iteration, **data)

    def close(self) -> None:
        """Close TensorBoard safely; never implicitly emit pending host metrics."""
        if self._tensorboard is None:
            return
        try:
            self._tensorboard.close()
        except Exception as exc:  # noqa: BLE001 - closing must not mask the run's outcome
            logger.warning("closing TensorBoard failed: %s", exc)
        self._tensorboard = None

    def _open_tensorboard(self) -> Any:
        if not self._tensorboard_opened:
            self._tensorboard_opened = True
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._tensorboard = SummaryWriter(log_dir=str(self._log_dir))
            except Exception as exc:  # noqa: BLE001 - TensorBoard is optional
                logger.warning("TensorBoard is unavailable, logging live metrics only: %s", exc)
        return self._tensorboard
