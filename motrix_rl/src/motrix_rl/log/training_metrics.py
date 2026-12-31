# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""One recording entry point for independently scheduled logs and terminal output."""

import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from motrix_env_core.rl.metrics import MetricSummary
from motrix_rl.console.data import EpisodeWindow, RateTracker
from motrix_rl.log.sink import MetricsSink
from motrix_rl.log.system_metrics import system_scalars
from motrix_rl.log.timing import TimingReport
from motrix_rl.system_metrics import SystemSampler


class TrainingMetrics:
    """Fan observations out to structural MetricsSink implementations.

    Caller owns closing outputs and initializing their progress/reductions.
    The dispatcher owns authoritative progress; no sink is a privileged logger
    or panel. A generator is materialized once so all outputs see the same samples.
    """

    def __init__(
        self,
        sinks: Sequence[MetricsSink],
        *,
        initial_iteration: int = 0,
        initial_env_steps: int = 0,
        system_sink: MetricsSink | None = None,
        system_interval_seconds: float = 1.0,
        recent_episodes: int = 100,
    ) -> None:
        self._episodes = EpisodeWindow(max_episodes=recent_episodes)
        self._env_rate = RateTracker()
        self._iteration_rate = RateTracker()
        now = time.monotonic()
        self._env_rate.update(initial_env_steps, now=now)
        self._iteration_rate.update(initial_iteration, now=now)
        self._last_rate_observation = now
        self._pending = False
        self._sinks = tuple(sinks)
        if len({id(sink) for sink in self._sinks}) != len(self._sinks):
            raise ValueError("Metrics sinks must be distinct objects")
        if system_sink is not None and not any(sink is system_sink for sink in self._sinks):
            raise ValueError("system_sink must be one of the connected sinks")
        self._system_sink = system_sink
        self._iteration = initial_iteration
        self._env_steps = initial_env_steps
        if system_interval_seconds <= 0.0:
            raise ValueError("system_interval_seconds must be positive")
        self._system_interval_seconds = system_interval_seconds
        self._last_system_sample: float | None = None
        self._system = SystemSampler() if system_sink is not None else None

    def start(self) -> None:
        """Anchor training time after boot; retain counters and buffered observations."""
        now = time.monotonic()
        self._env_rate.reset()
        self._iteration_rate.reset()
        self._env_rate.update(self.env_steps, now=now)
        self._iteration_rate.update(self.iteration, now=now)
        self._last_rate_observation = now
        for sink in self._sinks:
            sink.start(now=now)

    @property
    def iteration(self) -> int:
        return self._iteration

    @property
    def env_steps(self) -> int:
        return self._env_steps

    def record(self, metrics: Mapping[str, float | Iterable[float] | MetricSummary]) -> None:
        values = {
            key: value if isinstance(value, (float, int, MetricSummary)) else tuple(value)
            for key, value in metrics.items()
        }
        if any(
            value.count if isinstance(value, MetricSummary) else isinstance(value, (int, float)) or value
            for value in values.values()
        ):
            self._pending = True
        for sink in self._sinks:
            sink.record(values)

    def record_timings(self, report: TimingReport) -> None:
        """Share immutable totals; each output owns its aggregation window."""
        if report.roots:
            self._pending = True
        for sink in self._sinks:
            sink.record_timings(report)

    def record_episodes(self, returns: Iterable[float], lengths: Iterable[float]) -> None:
        """Consume newly completed episodes once and publish a shared recent mean.

        This window survives both output flushes. Empty increments preserve the
        last recent mean; no episode history is inferred from resumed counters.
        """
        self._episodes.add(returns, lengths)
        snapshot = self._episodes.snapshot()
        values: dict[str, float] = {}
        if snapshot.mean_return is not None:
            values["episode/recent_return_mean"] = snapshot.mean_return
            values["episode/recent_length_mean"] = snapshot.mean_length
        self.record(values)

    def advance(self, *, iterations: int = 1, env_steps: int) -> None:
        if iterations < 0 or env_steps < 0:
            raise ValueError("Metrics progress increments must be nonnegative")
        self._iteration += iterations
        self._env_steps += env_steps
        for sink in self._sinks:
            sink.advance(iterations=iterations, env_steps=env_steps)
        self._observe_rates(time.monotonic())

    def _observe_rates(self, now: float) -> None:
        self._last_rate_observation = now
        rates = {}
        for key, value in (
            ("throughput/env_steps_per_s", self._env_rate.update(self.env_steps, now=now)),
            ("throughput/iterations_per_s", self._iteration_rate.update(self.iteration, now=now)),
        ):
            if value is not None:
                rates[key] = value
        if rates:
            self.record(rates)

    def flush(self, *, force: bool = False) -> None:
        """Offer each sink an independent output opportunity.

        System observations have their own wall-clock cadence, never borrowed
        from an output. Device-to-host sampling remains the producer's policy.
        """
        now = time.monotonic()
        # Waiting for data is still a shared progress observation. Refreshing
        # the console must not independently compute a conflicting rate.
        if now - self._last_rate_observation >= 1.0:
            self._observe_rates(now)
        sample_due = self._last_system_sample is None or now - self._last_system_sample >= self._system_interval_seconds
        if self._pending and self._system is not None and (sample_due or force):
            values = system_scalars(self._system.sample())
            self._system_sink.record(values)
            self._last_system_sample = now
            self._pending = False
        for sink in self._sinks:
            sink.flush(force=force)

    def event(self, name: str, iteration: int | None = None, **data: Any) -> None:
        event_iteration = self.iteration if iteration is None else iteration
        for sink in self._sinks:
            sink.event(name, iteration=event_iteration, data=data)

    def checkpoint(self, path: str, *, iteration: int | None = None) -> None:
        self.event("checkpoint_saved", iteration=iteration, path=path)
