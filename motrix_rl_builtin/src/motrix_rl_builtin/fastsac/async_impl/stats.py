# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""FastSAC async statistics aggregation and terminal consumers."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from multiprocessing.queues import Queue as ProcessQueue
from queue import Empty
from typing import Protocol, TypedDict

from motrix_env_core.rl.metrics import CollectedMetrics, merge_collected_metrics
from motrix_rl.console.data import RateTracker
from motrix_rl.log.collector_stats import CollectorStats
from motrix_rl.log.timing import TimingReport, TimingWindow


@dataclass(frozen=True)
class AggregatedCollectorStats:
    mean_return: float | None
    mean_episode_length: float | None
    reward_terms: dict[str, float]
    env_metrics: CollectedMetrics
    policy_lag: float


def aggregate_collector_stats(per_collector: Mapping[int, CollectorStats | None]) -> AggregatedCollectorStats:
    """Keep gauge means equal-collector; combine episode sums/counts additively."""
    snapshots = [stats for stats in per_collector.values() if stats is not None]

    def mean(values: list[float | None]) -> float | None:
        present = [value for value in values if value is not None]
        return sum(present) / len(present) if present else None

    def mean_dicts(values: list[Mapping[str, float]]) -> dict[str, float]:
        keys = dict.fromkeys(key for items in values for key in items)
        return {
            key: sum(items[key] for items in values if key in items) / sum(key in items for items in values)
            for key in keys
        }

    env_metrics = CollectedMetrics()
    for stats in snapshots:
        env_metrics = merge_collected_metrics(env_metrics, stats.env_metrics)

    return AggregatedCollectorStats(
        mean_return=mean([stats.mean_return for stats in snapshots]),
        mean_episode_length=mean([stats.mean_episode_length for stats in snapshots]),
        reward_terms=mean_dicts([stats.reward_terms for stats in snapshots]),
        env_metrics=CollectedMetrics(
            gauges=mean_dicts([stats.env_metrics.gauges for stats in snapshots]),
            episodes=env_metrics.episodes,
        ),
        policy_lag=max((stats.diagnostics["policy_lag"] for stats in snapshots), default=0.0),
    )


class ControlLike(Protocol):
    collector_steps: int


class LearnerPayload(TypedDict, total=False):
    rank: int
    training_started: bool
    updates: int
    learn_ms: float | None
    learn_pct: float
    learner_timing: TimingReport
    buffer_size: float
    buffer_capacity: float
    metrics: dict[str, float] | None
    ring_fill: list[float | None]
    weight_version: int | None


class CheckpointNotice(TypedDict):
    step: int
    path: str


@dataclass
class AsyncTrainingStatsSource:
    """Parent-owned worker queues and mutable training-stat snapshots."""

    collector_data_queues: Sequence[ProcessQueue]
    learner_data_queue: ProcessQueue
    control: ControlLike
    num_envs: int
    num_collectors: int
    num_learners: int
    num_iterations: int
    resume_step: int
    per_collector_stats: dict[int, CollectorStats | None]
    learner_payloads: dict[int, LearnerPayload | None]

    pending_timings: TimingWindow = field(default_factory=TimingWindow)
    pending_env_metrics: CollectedMetrics = field(default_factory=CollectedMetrics)

    def drain_collectors(self) -> None:
        """Retain collector increments, including while joining queue producers."""
        for queue in self.collector_data_queues:
            try:
                while True:
                    snapshot = queue.get_nowait()
                    self.pending_env_metrics = merge_collected_metrics(self.pending_env_metrics, snapshot.env_metrics)
                    self.per_collector_stats[snapshot.collector_id] = snapshot
                    name = "collector" if self.num_collectors == 1 else f"collector[{snapshot.collector_id}]"
                    self.pending_timings.record(
                        TimingReport(tuple(replace(root, name=name) for root in snapshot.timings.roots))
                    )
            except Empty:
                pass

    def drain(self) -> list[CheckpointNotice]:
        checkpoint_notices: list[CheckpointNotice] = []
        self.drain_collectors()
        try:
            while True:
                payload = self.learner_data_queue.get_nowait()
                notice = payload.get("checkpoint_saved")
                if notice is not None:
                    checkpoint_notices.append(notice)
                else:
                    self.learner_payloads[payload["rank"]] = payload
                    name = "learner" if self.num_learners == 1 else f"learner[{payload['rank']}]"
                    self.pending_timings.record(
                        TimingReport(tuple(replace(root, name=name) for root in payload["learner_timing"].roots))
                    )
        except Empty:
            pass
        return checkpoint_notices

    def data_ready(self) -> bool:
        return (
            all(value is not None for value in self.per_collector_stats.values())
            and all(
                value is not None
                and (
                    value["training_started"]
                    or self.control.collector_steps >= self.num_iterations * self.num_collectors
                )
                for value in self.learner_payloads.values()
            )
            and self.control.collector_steps > 0
        )

    def handoff_gate_line(self) -> str:
        stats_marks = " ".join(
            f"c{i} {'✓' if self.per_collector_stats[i] is not None else '…'}" for i in range(self.num_collectors)
        )
        payload_marks = " ".join(
            f"l{rank} " + ("✓" if payload is not None and payload["training_started"] else "initializing first update…")
            for rank, payload in self.learner_payloads.items()
        )
        return f"panel data — stats: {stats_marks} | payloads: {payload_marks} | steps: {self.control.collector_steps}"


@dataclass(frozen=True)
class AsyncTrainingStats:
    """Normalized training statistics emitted for independent consumers."""

    step: int
    env_steps: int
    warmup_done: bool
    scalars: Mapping[str, float]
    env_metrics: CollectedMetrics = field(default_factory=CollectedMetrics)
    checkpoint_notices: tuple[CheckpointNotice, ...] = ()
    timings: TimingReport = TimingReport()


def metric_values(
    source: AsyncTrainingStatsSource,
    *,
    iteration: int,
    warming: bool,
    updates: int,
    updates_per_second: float | None,
    publishes_per_iteration: float | None,
) -> dict[str, float]:
    """Pure FastSAC aggregation and canonical naming; no cadence or mutable baselines."""
    collectors = aggregate_collector_stats(source.per_collector_stats)
    payloads = [payload for payload in source.learner_payloads.values() if payload is not None]
    primary = payloads[0] if payloads else None
    values: dict[str, float] = {
        "collector/policy_lag": collectors.policy_lag,
        "train/UTD": updates / max(iteration, 1),
        "learner/replay_warming": float(warming),
        "learner/learn_percent": sum(payload["learn_pct"] for payload in payloads) / len(payloads) if payloads else 0.0,
        **{f"reward/{key}": value for key, value in collectors.reward_terms.items()},
    }
    if collectors.mean_return is not None:
        values["episode/recent_return_mean"] = collectors.mean_return
    if collectors.mean_episode_length is not None:
        values["episode/recent_length_mean"] = collectors.mean_episode_length
    if updates_per_second is not None:
        values["learner/updates_per_s"] = updates_per_second
    if publishes_per_iteration is not None:
        values["learner/weight_publishes_per_iteration"] = publishes_per_iteration
    if primary is not None:
        fills = primary.get("ring_fill") or []
        values["collector/ring_fill"] = sum(fill for fill in fills if fill is not None)
        if primary.get("weight_version") is not None:
            values["learner/weight_version"] = primary["weight_version"]
        values["learner/buffer_size"] = primary["buffer_size"]
        values["learner/buffer_capacity"] = primary["buffer_capacity"]
        if primary["metrics"] is not None:
            values.update({f"train/{key}": value for key, value in primary["metrics"].items()})
    if source.num_collectors > 1:
        for index, snapshot in source.per_collector_stats.items():
            if snapshot is not None:
                values[f"collector/{index}/policy_lag"] = snapshot.diagnostics["policy_lag"]
            if primary is not None:
                fills = primary.get("ring_fill") or []
                fill = fills[index] if index < len(fills) else None
                if fill is not None:
                    values[f"collector/{index}/ring_fill"] = fill
    return values


class AsyncTrainingStatsAggregator:
    """Own only successive observation baselines, not source configuration or logging."""

    def __init__(self, *, learning_starts: int) -> None:
        self._learning_starts = learning_starts
        self._update_rate = RateTracker()
        self._last_iteration: int | None = None
        self._last_weight_version = 0
        self._was_warming: bool | None = None
        self._checkpoint_notices: list[CheckpointNotice] = []

    def collect(self, source: AsyncTrainingStatsSource) -> AsyncTrainingStats | None:
        self._checkpoint_notices.extend(source.drain())
        if not source.data_ready():
            return None
        iteration = source.control.collector_steps // source.num_collectors
        payloads = [payload for payload in source.learner_payloads.values() if payload is not None]
        primary = payloads[0] if payloads else None
        updates = primary["updates"] if primary is not None else 0
        updates_per_second = self._update_rate.update(updates, now=time.monotonic())
        warming = iteration < self._learning_starts
        was_warming = source.resume_step < self._learning_starts if self._was_warming is None else self._was_warming
        publishes_per_iteration = None
        if primary is not None and primary.get("weight_version") is not None:
            previous_iteration = source.resume_step if self._last_iteration is None else self._last_iteration
            publishes_per_iteration = (primary["weight_version"] - self._last_weight_version) / max(
                iteration - previous_iteration, 1
            )
        values = metric_values(
            source,
            iteration=iteration,
            warming=warming,
            updates=updates,
            updates_per_second=updates_per_second,
            publishes_per_iteration=publishes_per_iteration,
        )
        self._last_iteration = iteration
        self._was_warming = warming
        if primary is not None and primary.get("weight_version") is not None:
            self._last_weight_version = primary["weight_version"]
        return self._report(source, values, was_warming and not warming)

    def finish(self, source: AsyncTrainingStatsSource) -> AsyncTrainingStats:
        """Deliver received increments even if workers stopped before training was ready."""
        sample = self.collect(source)
        return sample if sample is not None else self._report(source, {}, False)

    def _report(
        self, source: AsyncTrainingStatsSource, scalars: Mapping[str, float], warmup_done: bool
    ) -> AsyncTrainingStats:
        timings = source.pending_timings.snapshot()
        source.pending_timings.clear()
        env_metrics = CollectedMetrics(
            gauges={
                f"env/{key}": value
                for key, value in aggregate_collector_stats(source.per_collector_stats).env_metrics.gauges.items()
            },
            episodes=source.pending_env_metrics.episodes,
        )
        source.pending_env_metrics = CollectedMetrics()
        checkpoint_notices = tuple(self._checkpoint_notices)
        self._checkpoint_notices.clear()
        return AsyncTrainingStats(
            step=source.control.collector_steps // source.num_collectors,
            env_steps=source.control.collector_steps * (source.num_envs // source.num_collectors),
            warmup_done=warmup_done,
            scalars=scalars,
            env_metrics=env_metrics,
            timings=timings,
            checkpoint_notices=checkpoint_notices,
        )
