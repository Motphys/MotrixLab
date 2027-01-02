# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Metric aggregation and sampling owned by one console consumer."""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

from motrix_env_core.rl.metrics import MetricSummary
from motrix_rl.console.data import PanelClock
from motrix_rl.console.panel import EpisodeSummary, ThroughputSummary, TimingNode, TimingView, TrainingPanelStats
from motrix_rl.log.accumulator import MetricAccumulator
from motrix_rl.log.timing import TimingReport, TimingScope, TimingWindow
from motrix_rl.system_metrics import SystemSampler

if TYPE_CHECKING:
    from motrix_rl.console.panel import TrainingPanelSession


def _display_timings(report: TimingReport) -> tuple[TimingNode, ...]:
    def project(scope: TimingScope, root_calls: int) -> TimingNode:
        return TimingNode(
            scope.name,
            scope.total_s * 1000.0 / root_calls if root_calls else None,
            tuple(project(child, root_calls) for child in scope.children),
            scope.calls / root_calls if root_calls else 0.0,
        )

    return tuple(project(root, root.calls) for root in report.roots)


def _project_summary(
    values: Mapping[str, float], keys: tuple[str, str] | None, hidden: set[str]
) -> tuple[float | None, float | None]:
    """Project observations and hide only exact keys present in the mapping."""
    if keys is None:
        return None, None
    hidden.update(key for key in keys if key in values)
    return values.get(keys[0]), values.get(keys[1])


class MetricsPanel:
    """Independent panel window, progress counters and host sampler.

    Scalar observations retain their own reduction policy. Structured timing roots
    accumulate totals and calls in an independent window; the latest completed
    window stays visible until a new report for that root arrives.
    """

    def __init__(
        self,
        session: TrainingPanelSession,
        *,
        total_iterations: int,
        initial_iteration: int = 0,
        initial_env_steps: int = 0,
        reductions: Mapping[str, Literal["mean", "last"]] | None = None,
        default_reduction: Literal["mean", "last"] = "last",
        throughput_summary: ThroughputSummary | None = ThroughputSummary(),
        episode_summary: EpisodeSummary | None = EpisodeSummary(),
        timing_view: TimingView = TimingView(),
    ) -> None:
        self._timing_view = timing_view
        self._session = session
        self._throughput_summary = throughput_summary
        self._episode_summary = episode_summary
        self._latest: TrainingPanelStats | None = None
        self._last_refresh = 0.0
        self._last_checkpoint: str | None = None
        self._window = MetricAccumulator(reductions=reductions, default_reduction=default_reduction)
        self._values: dict[str, float] = {}
        self._timings = TimingWindow()
        self._latest_timings: dict[str, TimingNode] = {}
        self._total_iterations = total_iterations
        self._initial_iteration = initial_iteration
        self._iteration = initial_iteration
        self._env_steps = initial_env_steps
        now = time.monotonic()
        self._clock = PanelClock(start=now)
        self._system = SystemSampler()

    def start(self, *, now: float) -> None:
        """Anchor elapsed time to the current invocation."""
        if not self._session._is_active(self):
            return
        self._clock.restart(now=now)

    def record(self, values: Mapping[str, float | Iterable[float] | MetricSummary]) -> None:
        if not self._session._is_active(self):
            return
        self._window.record(values)

    def record_timings(self, report: TimingReport) -> None:
        if self._session._is_active(self):
            self._timings.record(report)

    def advance(self, *, iterations: int = 1, env_steps: int) -> None:
        """Advance invocation-owned counters by increments, including on resume."""
        if not self._session._is_active(self):
            return
        self._iteration += iterations
        self._env_steps += env_steps

    @property
    def iteration(self) -> int:
        return self._iteration

    @property
    def env_steps(self) -> int:
        return self._env_steps

    def due(self) -> bool:
        """Whether aggregation and hardware sampling can produce a frame now."""
        return self._session._is_active(self) and (
            self._last_refresh == 0.0 or time.monotonic() - self._last_refresh >= self._session.interval_seconds
        )

    def flush(self, *, force: bool = False) -> None:
        """Aggregate pending observations and render only at display cadence."""
        if not self._session._is_active(self) or (not force and not self.due()):
            return
        stats = self.snapshot()
        if stats is not None:
            self._emit(stats, force=True)

    def _emit(self, stats: TrainingPanelStats, *, force: bool = False) -> None:
        if not self._session._is_active(self):
            return
        if self._last_checkpoint is not None and stats.checkpoint_path != self._last_checkpoint:
            stats = replace(stats, checkpoint_path=self._last_checkpoint)
        self._latest = stats
        if force or self.due():
            self._session._draw(stats)
            self._last_refresh = time.monotonic()

    def event(self, name: str, *, iteration: int, data: Mapping[str, Any]) -> None:
        """Display checkpoint events; other event types do not alter this phase."""
        if not self._session._is_active(self) or name != "checkpoint_saved":
            return
        path = str(data["path"])
        self._last_checkpoint = path
        if self._latest is not None:
            self._emit(replace(self._latest, checkpoint_path=path), force=True)
        else:
            print(f"saved checkpoint {path}")

    def snapshot(self) -> TrainingPanelStats | None:
        """Build a snapshot, consuming this phase's pending aggregation window."""
        if not self._session._is_active(self):
            return self._latest
        self._values.update(self._window.snapshot())
        self._window.clear()
        for root in _display_timings(self._timings.snapshot()):
            self._latest_timings[root.name] = root
        self._timings.clear()
        timings = tuple(self._latest_timings.values())
        system = self._system.sample()
        now = time.monotonic()
        summary = self._throughput_summary
        episode = self._episode_summary
        hidden: set[str] = set()
        steps_per_second, iterations_per_second = _project_summary(
            self._values,
            (summary.env_steps_key, summary.iterations_key) if summary is not None else None,
            hidden,
        )
        mean_return, mean_episode_length = _project_summary(
            self._values,
            (episode.return_key, episode.length_key) if episode is not None else None,
            hidden,
        )
        return TrainingPanelStats(
            checkpoint_path=self._last_checkpoint,
            iteration=self._iteration,
            total_iterations=self._total_iterations,
            initial_iteration=self._initial_iteration,
            steps_per_second=steps_per_second,
            iterations_per_second=iterations_per_second,
            overview_hidden_metrics=frozenset(hidden),
            show_throughput=summary is not None,
            show_episode_summary=episode is not None,
            elapsed_seconds=self._clock.elapsed(now=now),
            mean_return=mean_return,
            mean_episode_length=mean_episode_length,
            learn_percent=self._values.get("learner/learn_percent", 0.0),
            warming=bool(self._values.get("learner/replay_warming", 0.0)),
            buffer_size=self._values.get("learner/buffer_size"),
            buffer_capacity=self._values.get("learner/buffer_capacity"),
            metrics=dict(self._values),
            timings=timings,
            show_timing_overview=self._timing_view.overview,
            cpu_load=system.cpu_load,
            gpu_utilization_percent=system.gpu_utilization_percent,
            memory_usage=system.memory_usage,
            gpu_memory_usage=system.gpu_memory_usage,
            gpu_devices=system.gpu_devices,
        )
