# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Repeatable collector observation snapshots, not incremental sample records."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import torch

from motrix_rl.console.data import EpisodeWindow, EpisodeWindowStats
from motrix_rl.console.panel import TimingNode
from motrix_rl.console.timing import PerfTimingWindow, timing_nodes_from_paths
from motrix_rl.log.tensor_window import DeviceEpisodeHistory


@dataclass(frozen=True)
class CollectorStats:
    """Latest observations from one collector; reading again adds no samples.

    ``episodes`` is cumulative for this collector invocation. Episode means
    describe the producer's recent completed-episode window, not necessarily
    those cumulative episodes: never use the count as their averaging weight.
    None means no completed episode has supplied a mean yet; nonfinite values
    after episodes exist remain observations (e.g. divergence), not missing data.

    Reward terms/timings describe the producer's reporting window; env metrics
    and diagnostics are latest observations. The producer defines these windows
    and metric names. Consumers must not feed repeated snapshots into an
    incremental mean accumulator. These mappings are owned snapshot copies.
    """

    collector_id: int
    episodes: int
    mean_return: float | None
    mean_episode_length: float | None
    reward_terms: Mapping[str, float]
    env_metrics: Mapping[str, float]
    diagnostics: Mapping[str, float]
    timings: tuple[TimingNode, ...]


@dataclass(frozen=True)
class CompletedEpisodes:
    """Completed-episode samples consumed once, independent of repeatable snapshots."""

    returns: tuple[float, ...]
    lengths: tuple[int, ...]


class CollectorStatsTracker:
    """Own collector observation windows without depending on an environment.

    Completed episodes remain in a bounded recent window with a cumulative
    count. Reward/timing report windows reset at snapshot; latest observations
    persist. Per-environment raw returns/lengths are retained across snapshots;
    reset only discards unfinished trajectories, never resets the environment.
    Inputs to record_step are original rewards, before algorithm bootstrap,
    and explicit episode boundaries; input tensors are never modified.
    Each timing record is one successful batch, including explicit
    zeros for stages skipped in that batch (e.g. infrequent weight polling).
    """

    def __init__(
        self,
        collector_id: int,
        *,
        num_envs: int,
        device: torch.device,
        recent_episodes: int = 100,
        collect_episode_deltas: bool = False,
        perf_window: PerfTimingWindow | None = None,
    ) -> None:
        self._perf_window = perf_window
        self._returns = torch.zeros(num_envs, device=device)
        self._lengths = torch.zeros(num_envs, device=device, dtype=torch.long)
        self._collect_episode_deltas = collect_episode_deltas
        self._completed_returns: list[float] = []
        self._completed_lengths: list[int] = []
        self._collector_id = collector_id
        self._episodes = EpisodeWindow(max_episodes=recent_episodes)
        self._device_history = (
            DeviceEpisodeHistory(num_envs, device, recent_episodes)
            if device.type == "cuda" and not collect_episode_deltas
            else None
        )
        self._reward_sums: dict[str, float | torch.Tensor] = {}
        self._reward_count = 0
        self._timing_sums: dict[str, float] = {}
        self._timing_count = 0
        self._env_metrics: dict[str, float | torch.Tensor] = {}
        self._diagnostics: dict[str, float] = {}

    @torch.no_grad()
    def record_step(
        self,
        rewards: torch.Tensor,
        episode_done: torch.Tensor,
        *,
        reward_terms: Mapping[str, torch.Tensor | np.ndarray],
        metrics: Mapping[str, float | torch.Tensor],
    ) -> None:
        """Consume raw rewards and batch reward terms; retain environment metrics until publication."""
        self._returns.add_(rewards)
        self._lengths.add_(1)
        if self._device_history is None:
            ids = torch.nonzero(episode_done, as_tuple=False).flatten()
            if ids.numel():
                self.add_episodes(self._returns[ids].tolist(), self._lengths[ids].tolist())
                self.reset(ids)
        else:
            episode_done = episode_done.bool()
            self._device_history.append(self._returns, self._lengths, episode_done)
            self._returns.masked_fill_(episode_done, 0)
            self._lengths.masked_fill_(episode_done, 0)
        self.record_reward_terms(
            {key: torch.as_tensor(value).detach().float().mean() for key, value in reward_terms.items()}
        )
        self.set_env_metrics(metrics)

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Discard unfinished statistics on explicit reopen, without recording an episode."""
        if env_ids is None:
            self._returns.zero_()
            self._lengths.zero_()
        else:
            self._returns[env_ids] = 0.0
            self._lengths[env_ids] = 0

    def add_episodes(self, returns: Iterable[float], lengths: Iterable[float]) -> None:
        return_values, length_values = list(returns), list(lengths)
        if self._device_history is None:
            self._episodes.add(return_values, length_values)
        else:
            if len(return_values) != len(length_values):
                raise ValueError("returns and lengths must have the same number of values")
            newest = self._returns.new_tensor([return_values, length_values], dtype=torch.float64).flip((1,))
            self._device_history.add(newest)
        if self._collect_episode_deltas:
            self._completed_returns.extend(return_values)
            self._completed_lengths.extend(int(value) for value in length_values)

    def take_episodes(self) -> CompletedEpisodes:
        """Consume delta samples; snapshot/reset never consume completed episodes."""
        result = CompletedEpisodes(tuple(self._completed_returns), tuple(self._completed_lengths))
        self._completed_returns.clear()
        self._completed_lengths.clear()
        return result

    def record_reward_terms(self, values: Mapping[str, float | torch.Tensor]) -> None:
        """Record one reward-term observation; absent terms contribute zero."""
        if not values:
            return
        for key, value in values.items():
            self._reward_sums[key] = self._reward_sums.get(key, 0.0) + value
        self._reward_count += 1

    def set_env_metrics(self, values: Mapping[str, float | torch.Tensor]) -> None:
        self._env_metrics = {
            key: value.detach().float().mean() if isinstance(value, torch.Tensor) else value
            for key, value in values.items()
        }

    def set_diagnostics(self, values: Mapping[str, float]) -> None:
        self._diagnostics = dict(values)

    def record_timings(self, seconds: Mapping[str, float]) -> None:
        """Add one successful batch's host-wall durations, in seconds."""
        for key, value in seconds.items():
            self._timing_sums[key] = self._timing_sums.get(key, 0.0) + value
        self._timing_count += 1

    def snapshot(self) -> CollectorStats:
        """Copy observations and reset report windows, retaining recent episodes.

        Profiler sub-scopes are consumed as a tree, not averaged again. Their
        parent duration remains the collector's own inclusive wall measurement.
        """
        if self._device_history is None:
            episodes = self._episodes.snapshot()
        else:
            ret, length, count = self._device_history.summary()
            episodes = EpisodeWindowStats(ret if count else None, length if count else None, count)
        timing_ms = {key: seconds * 1000.0 / max(self._timing_count, 1) for key, seconds in self._timing_sums.items()}
        timings = timing_nodes_from_paths(timing_ms)
        if self._perf_window is not None:
            children = self._perf_window.snapshot()
            if children:
                parent = self._perf_window.parent
                timings = (
                    tuple(
                        TimingNode(node.name, node.duration_ms, children) if node.name == parent else node
                        for node in timings
                    )
                    if any(node.name == parent for node in timings)
                    else (*timings, TimingNode(parent, None, children))
                )
        result = CollectorStats(
            collector_id=self._collector_id,
            episodes=episodes.episodes,
            mean_return=episodes.mean_return,
            mean_episode_length=episodes.mean_length,
            reward_terms={key: float(value) / self._reward_count for key, value in self._reward_sums.items()},
            env_metrics={key: float(value) for key, value in self._env_metrics.items()},
            diagnostics=dict(self._diagnostics),
            timings=timings,
        )
        self._reward_sums.clear()
        self._reward_count = 0
        self._timing_sums = dict.fromkeys(self._timing_sums, 0.0)
        self._timing_count = 0
        return result
