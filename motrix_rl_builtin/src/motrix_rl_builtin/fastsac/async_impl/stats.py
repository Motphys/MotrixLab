# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""FastSAC async statistics aggregation and terminal consumers."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from multiprocessing.queues import Queue as ProcessQueue
from queue import Empty
from typing import Protocol, TypedDict

from motrix_rl.console.data import RateTracker
from motrix_rl.console.panel import TimingNode
from motrix_rl.log.collector_stats import CollectorStats


def timing_mean(values: list[float]) -> float:
    """Mean of a non-empty timing sample list."""
    return sum(values) / len(values)


@dataclass(frozen=True)
class AggregatedCollectorStats:
    mean_return: float | None
    mean_episode_length: float | None
    episodes: int
    reward_terms: dict[str, float]
    env_metrics: dict[str, float]
    policy_lag: float
    timing_ms: dict[str, float]


def _timing_values(nodes: tuple[TimingNode, ...], prefix: str = "") -> dict[str, float]:
    values: dict[str, float] = {}
    for node in nodes:
        path = f"{prefix}.{node.name}" if prefix else node.name
        if node.duration_ms is not None:
            values[path] = node.duration_ms
        values.update(_timing_values(node.children, path))
    return values


def aggregate_collector_stats(per_collector: Mapping[int, CollectorStats | None]) -> AggregatedCollectorStats:
    """Preserve FastSAC's equal-collector means; cumulative counts are not weights."""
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

    return AggregatedCollectorStats(
        mean_return=mean([stats.mean_return for stats in snapshots]),
        mean_episode_length=mean([stats.mean_episode_length for stats in snapshots]),
        episodes=sum(stats.episodes for stats in snapshots),
        reward_terms=mean_dicts([stats.reward_terms for stats in snapshots]),
        env_metrics=mean_dicts([stats.env_metrics for stats in snapshots]),
        policy_lag=max((stats.diagnostics["policy_lag"] for stats in snapshots), default=0.0),
        timing_ms=mean_dicts([_timing_values(stats.timings) for stats in snapshots]),
    )


class ControlLike(Protocol):
    collector_steps: int


class LearnerPayload(TypedDict, total=False):
    rank: int
    training_started: bool
    updates: int
    learn_ms: float | None
    learn_pct: float
    learner_timing: tuple[TimingNode, ...]
    buffer_size: float
    buffer_capacity: float
    metrics: dict[str, float] | None
    ring_fill: list[float | None]
    weight_version: int
    checkpoint_path: str | None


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

    def drain(self) -> list[CheckpointNotice]:
        checkpoint_notices: list[CheckpointNotice] = []
        for queue in self.collector_data_queues:
            try:
                while True:
                    snapshot = queue.get_nowait()
                    self.per_collector_stats[snapshot.collector_id] = snapshot
            except Empty:
                pass
        try:
            while True:
                payload = self.learner_data_queue.get_nowait()
                notice = payload.get("checkpoint_saved")
                if notice is not None:
                    checkpoint_notices.append(notice)
                else:
                    self.learner_payloads[payload["rank"]] = payload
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
    updates: int
    scalars: Mapping[str, float]
    checkpoint_notices: tuple[CheckpointNotice, ...] = ()


class AsyncTrainingStatsAggregator:
    """Aggregate source payloads into normalized training statistics."""

    def __init__(self, *, learning_starts: int) -> None:
        self._learning_starts = learning_starts
        self._num_envs = 0
        self._num_collectors = 0
        self._num_learners = 0
        self._update_rate = RateTracker()
        self._last_observed_step: int | None = None
        self._last_updates = 0
        self._last_weight_version = 0
        self._was_warming = learning_starts > 0

    def collect(self, source: AsyncTrainingStatsSource) -> AsyncTrainingStats | None:
        checkpoint_notices = source.drain()
        if not source.data_ready():
            return None
        self._num_envs = source.num_envs
        self._num_collectors = source.num_collectors
        self._num_learners = source.num_learners
        if self._last_observed_step is None:
            self._last_observed_step = source.resume_step
            self._was_warming = source.resume_step < self._learning_starts

        collector_steps = source.control.collector_steps
        step = collector_steps // self._num_collectors
        now = time.monotonic()
        last_stats = aggregate_collector_stats(source.per_collector_stats)
        payloads = [payload for payload in source.learner_payloads.values() if payload]
        primary = payloads[0] if payloads else None
        warming = step < self._learning_starts
        learn_percent = timing_mean([payload["learn_pct"] for payload in payloads]) if payloads else 0.0
        updates = primary["updates"] if primary else self._last_updates
        utd = updates / max(step, 1)
        scalars = self._scalars(
            last_stats,
            primary,
            payloads,
            source.per_collector_stats,
            step,
            now,
            updates,
            utd,
            learn_percent,
        )
        warmup_done = self._was_warming and not warming
        self._was_warming = warming
        self._last_observed_step = step
        self._last_updates = updates
        if primary is not None and primary.get("weight_version") is not None:
            self._last_weight_version = primary["weight_version"]
        return AsyncTrainingStats(
            step=step,
            env_steps=collector_steps * (self._num_envs // self._num_collectors),
            warmup_done=warmup_done,
            updates=updates,
            scalars=scalars,
            checkpoint_notices=tuple(checkpoint_notices),
        )

    def _scalars(
        self,
        last_stats: AggregatedCollectorStats,
        primary: LearnerPayload | None,
        payloads: list[LearnerPayload],
        per_collector_stats: Mapping[int, CollectorStats | None],
        step: int,
        now: float,
        updates: int,
        utd: float,
        learn_percent: float,
    ) -> dict[str, float]:
        scalars: dict[str, float] = {}
        if last_stats.mean_return is not None:
            scalars["episode/recent_return_mean"] = last_stats.mean_return
        if last_stats.mean_episode_length is not None:
            scalars["episode/recent_length_mean"] = last_stats.mean_episode_length
        updates_per_second = self._update_rate.update(updates, now=now)
        if updates_per_second is not None:
            scalars["learner/updates_per_s"] = updates_per_second
        scalars["collector/policy_lag"] = last_stats.policy_lag
        if primary and primary.get("weight_version") is not None:
            scalars["learner/weight_publishes_per_iteration"] = (
                primary["weight_version"] - self._last_weight_version
            ) / max(step - self._last_observed_step, 1)
        if primary:
            fills = primary.get("ring_fill") or []
            scalars["collector/ring_fill"] = sum(fill for fill in fills if fill is not None)
            if primary.get("weight_version") is not None:
                scalars["learner/weight_version"] = primary["weight_version"]
        scalars["train/UTD"] = utd
        if self._num_collectors > 1:
            for index in range(self._num_collectors):
                stats = per_collector_stats.get(index)
                if stats:
                    scalars[f"collector/{index}/policy_lag"] = stats.diagnostics["policy_lag"]
                if primary:
                    fill = (primary.get("ring_fill") or [None] * self._num_collectors)[index]
                    if fill is not None:
                        scalars[f"collector/{index}/ring_fill"] = fill
        scalars["learner/replay_warming"] = float(step < self._learning_starts)
        scalars["learner/learn_percent"] = learn_percent
        scalars["timing/collector/total_s"] = last_stats.timing_ms.get("collect", 0.0) / 1000.0
        scalars.update(
            {
                f"timing/collector/{key.replace('.', '/')}_s": value / 1000.0
                for key, value in last_stats.timing_ms.items()
                if key != "collect"
            }
        )
        for payload in payloads:
            root = "learner" if self._num_learners == 1 else f"learner[{payload['rank']}]"
            if payload["learn_ms"] is not None:
                scalars[f"timing/{root}/total_s"] = payload["learn_ms"] / 1000.0
            scalars.update(
                {
                    f"timing/{root}/{key.replace('.', '/')}_s": value / 1000.0
                    for key, value in _timing_values(payload["learner_timing"]).items()
                }
            )
        if primary:
            scalars["learner/buffer_size"] = primary["buffer_size"]
            scalars["learner/buffer_capacity"] = primary["buffer_capacity"]
        scalars.update({f"env/{key}": value for key, value in last_stats.env_metrics.items()})
        scalars.update({f"reward/{key}": value for key, value in last_stats.reward_terms.items()})
        if primary and primary["metrics"] is not None:
            scalars.update({f"train/{key}": value for key, value in primary["metrics"].items()})
        return scalars
