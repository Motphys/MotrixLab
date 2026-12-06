# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Algorithm-private learner log windows; no model or transport ownership."""

from multiprocessing.queues import Queue
from queue import Full

from motrix_rl.log.schedule import IterationLogSchedule
from motrix_rl.log.tensor_window import TensorMetricWindow
from motrix_rl.log.timing import TimingReport, TimingScope, TimingWindow
from motrix_rl_builtin.fastsac.async_impl.stats import LearnerPayload


class LearnerStatsPublisher:
    """Aggregate independent timing samples and send nonblocking log windows.

    The caller samples rings and supplies model observations only at publication
    boundaries. Metric tensors remain on device until that boundary. A full
    consumer queue drops the completed window, including its diagnostics, rather
    than carrying stale observations into the next window.
    """

    def __init__(self, queue: Queue, *, rank: int, interval: int, resume_step: int, now: float) -> None:
        self._queue = queue
        self._rank = rank
        self._schedule = IterationLogSchedule(interval, initial_iteration=resume_step)
        self._timing = TimingWindow()
        self._train_s = 0.0
        self._train_calls = 0
        self._window_start = now
        self._cycle_s = 0.0
        self._cycle_calls = 0
        self._record_anchored = False
        self._training_started = False
        self._first_payload = True
        self._first_update = False

    def anchor_record(self, now: float) -> None:
        """Anchor utilization to first ingestion, excluding concurrent startup wait.

        Call before recording the first successful drain. Earlier idle samples
        remain visible, as before; only the utilization wall-clock origin moves.
        """
        if not self._record_anchored:
            self._window_start = now
            self._record_anchored = True

    def record_cycle(self, seconds: float) -> None:
        """Measure one worker-loop invocation independently of publication cadence."""
        self._cycle_s += seconds
        self._cycle_calls += 1

    def record_drain(self, seconds: float) -> None:
        self._timing.record(TimingReport((TimingScope("drain", seconds, 1),)))

    def record_decision(self, timing: TimingReport, *, trained: bool) -> None:
        """Keep scheduling/waits even when no update ran; utilization counts updates only."""
        self._first_update = self._first_update or (trained and not self._training_started)
        self._training_started = self._training_started or trained
        for scope in timing.roots:
            if scope.name == "update":
                self._train_s += scope.total_s
                self._train_calls += scope.calls
        self._timing.record(timing)

    def record_idle(self, seconds: float) -> None:
        self._timing.record(TimingReport((TimingScope("idle", seconds, 1),)))

    def due(self, step: int) -> bool:
        return self._first_payload or self._first_update or self._schedule.due(step)

    def publish(
        self,
        step: int,
        *,
        now: float,
        warming: bool,
        updates: int,
        buffer_size: int,
        buffer_capacity: int,
        ring_fill: list[float | None],
        weight_version: int | None,
        metrics_window: TensorMetricWindow,
    ) -> None:
        """Send and reset a completed window, including a final partial window."""
        metrics = metrics_window.stats_and_reset() if self._training_started and not warming else None
        report = self._timing.snapshot()
        if self._cycle_calls or report.roots:
            report = TimingReport((TimingScope("learner", self._cycle_s, self._cycle_calls, report.roots),))
        payload: LearnerPayload = {
            "rank": self._rank,
            "updates": updates,
            "training_started": self._training_started,
            "metrics": metrics,
            "learn_ms": 1000.0 * self._train_s / self._train_calls if self._train_calls else None,
            "learn_pct": 100.0 * self._train_s / max(now - self._window_start, 1e-9),
            "learner_timing": report,
            "buffer_size": buffer_size,
            "buffer_capacity": buffer_capacity,
            "ring_fill": ring_fill,
            "weight_version": weight_version,
        }
        try:
            self._queue.put_nowait(payload)
        except Full:
            pass
        self._window_start = now
        self._first_payload = False
        self._first_update = False
        self._timing.clear()
        self._cycle_s = 0.0
        self._cycle_calls = 0
        self._train_s = 0.0
        self._train_calls = 0
        self._schedule.mark_logged(step)
