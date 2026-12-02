# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Metric aggregation and sampling owned by one console consumer."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

from motrix_rl.console.data import PanelClock
from motrix_rl.console.panel import EpisodeSummary, ThroughputSummary, TimingNode, TimingView, TrainingPanelStats
from motrix_rl.log.accumulator import MetricAccumulator
from motrix_rl.system_metrics import SystemSampler

if TYPE_CHECKING:
    from motrix_rl.console.panel import TrainingPanelSession


def _timing_tree(values: Mapping[str, float]) -> tuple[TimingNode, ...]:
    durations: dict[tuple[str, ...], float] = {}
    paths: dict[tuple[str, ...], None] = {}
    for key, value in values.items():
        parts = key.split("/")[1:]
        if not parts or not parts[-1].endswith("_s"):
            continue
        if parts[-1] == "total_s":
            parts.pop()
        else:
            parts[-1] = parts[-1][:-2]
        path = tuple(parts)
        if not path:
            continue
        durations[path] = value * 1000.0
        for length in range(1, len(path) + 1):
            paths[path[:length]] = None

    def node(path: tuple[str, ...]) -> TimingNode:
        children = tuple(node(child) for child in paths if len(child) == len(path) + 1 and child[:-1] == path)
        return TimingNode(path[-1], durations.get(path), children)

    return tuple(node(path) for path in paths if len(path) == 1)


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

    Missing metrics remain visible unless a complete timing report replaces
    their root. Shared timing keys retain all samples in the current window.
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
        self._timing_keys: dict[str, set[str]] = {}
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

    def record(self, values: Mapping[str, float | Iterable[float]]) -> None:
        if not self._session._is_active(self):
            return
        reported: dict[str, set[str]] = {}
        for key in values:
            if key.startswith(self._timing_view.prefix):
                relative = key[len(self._timing_view.prefix) :].split("/")
                if len(relative) >= 2:
                    reported.setdefault(relative[0], set()).add(key)
        for root, keys in reported.items():
            previous = self._timing_keys.setdefault(root, set())
            if f"{self._timing_view.prefix}{root}/total_s" in keys:
                # The newest complete report defines this root's key set, but
                # shared keys keep their pending samples for mean reductions.
                removed = previous - keys
                for key in removed:
                    self._values.pop(key, None)
                self._window.discard(removed)
                previous.clear()
            previous.update(keys)
        self._window.record(values)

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
        routed_timing = {key: value for key, value in self._values.items() if key.startswith(self._timing_view.prefix)}
        timing = {"timing/" + key[len(self._timing_view.prefix) :]: value for key, value in routed_timing.items()}
        extras = {
            key: value
            for key, value in routed_timing.items()
            if not key.endswith("_s")
            or "/" not in key[len(self._timing_view.prefix) :]
            or key == self._timing_view.prefix + "total_s"
        }
        system = self._system.sample()
        now = time.monotonic()
        collect_ms = timing.get("timing/collector/total_s", 0.0) * 1000.0
        if "timing/learner/total_s" in timing:
            learn_ms = timing["timing/learner/total_s"] * 1000.0
        else:
            learner_seconds = [
                value
                for key, value in timing.items()
                if re.fullmatch(r"timing/learner\[\d+\]/total_s", key) and math.isfinite(value) and value >= 0.0
            ]
            learn_ms = 1000.0 * sum(learner_seconds) / len(learner_seconds) if learner_seconds else 0.0
        summary = self._throughput_summary
        episode = self._episode_summary
        hidden: set[str] = set() if self._timing_view.overview else set(routed_timing)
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
            collect_ms=collect_ms,
            learn_ms=learn_ms,
            learn_percent=self._values.get("learner/learn_percent", 0.0),
            warming=bool(self._values.get("learner/replay_warming", 0.0)),
            buffer_size=self._values.get("learner/buffer_size"),
            buffer_capacity=self._values.get("learner/buffer_capacity"),
            metrics=dict(self._values),
            timings=_timing_tree(timing),
            timing_extras=extras,
            cpu_load=system.cpu_load,
            gpu_utilization_percent=system.gpu_utilization_percent,
            memory_usage=system.memory_usage,
            gpu_memory_usage=system.gpu_memory_usage,
            gpu_devices=system.gpu_devices,
        )
