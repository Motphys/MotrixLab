# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Algorithm-private learner log windows; no model or transport ownership."""

from collections.abc import Mapping
from multiprocessing.queues import Queue
from queue import Full

from motrix_rl.console.data import TimingWindow
from motrix_rl.console.panel import TimingNode
from motrix_rl.log.schedule import IterationLogSchedule
from motrix_rl.log.tensor_window import TensorMetricWindow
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
        self._phase_keys: set[str] = set()
        self._breakdown_keys: set[str] = set()
        self._window_start = now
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

    def record_drain(self, seconds: float) -> None:
        self._timing.add("drain", seconds)
        self._phase_keys.add("drain")

    def record_train(self, seconds: float, *, breakdown_ms: Mapping[str, float], publish_ms: float) -> None:
        self._first_update = self._first_update or not self._training_started
        self._training_started = True
        self._timing.add("train", seconds)
        # Each stage retains its own sample denominator, including sparse actor
        # updates. The agent total is a call cost, not a per-gradient-step cost.
        for key, value in breakdown_ms.items():
            self._timing.add(f"update.{key}", value / 1000.0)
            self._breakdown_keys.add(key)
        self._timing.add("update.publish", publish_ms / 1000.0)
        self._breakdown_keys.add("publish")

    def record_idle(self, seconds: float, *, ring_empty: bool) -> None:
        phase = "ring wait" if ring_empty else "gate wait"
        self._timing.add(phase, seconds)
        self._phase_keys.add(phase)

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
        timing = self._timing
        items = [
            TimingNode(key, timing.mean_ms(key))
            for key in ("drain", "ring wait", "gate wait")
            if key in self._phase_keys
        ]
        if self._breakdown_keys:
            # Never synthesize an unmeasured total by summing child stages.
            update_ms = (
                timing.mean_ms("update.total") + timing.mean_ms("update.publish")
                if "total" in self._breakdown_keys
                else None
            )
            items.append(
                TimingNode(
                    "update",
                    update_ms,
                    tuple(
                        TimingNode(key, timing.mean_ms(f"update.{key}"))
                        for key in sorted(self._breakdown_keys)
                        if key != "total"
                    ),
                )
            )
        payload: LearnerPayload = {
            "rank": self._rank,
            "updates": updates,
            "training_started": self._training_started,
            "metrics": metrics,
            "learn_ms": timing.mean_ms("train"),
            "learn_pct": 100.0 * timing.total_seconds("train") / max(now - self._window_start, 1e-9),
            "learner_timing": tuple(items),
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
        timing.reset()
        self._phase_keys.clear()
        self._breakdown_keys.clear()
        self._schedule.mark_logged(step)
