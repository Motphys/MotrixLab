# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector-owned transition statistics with independently drained reports."""

from collections.abc import Mapping

import torch

from motrix_env_core.rl.metrics import CollectedMetrics, EpisodeMetricBatch
from motrix_rl.log.collector_stats import CompletedEpisodes, EpisodeStats, EpisodeStatsTracker
from motrix_rl.log.metric_buffer import MetricBuffer
from motrix_rl.log.tensor_window import TensorMetricWindow


class CollectorMetrics:
    """Record original transitions without owning simulation or report cadence.

    Return/length state uses the supplied device; environment metric tensors
    retain their source devices. Reward terms report a time mean of per-step
    environment means. Each report stream drains independently so a collector
    can publish episodes and rewards more frequently than environment gauges.
    """

    def __init__(
        self,
        *,
        num_envs: int,
        device: torch.device,
        recent_episodes: int = 100,
        collect_episode_deltas: bool = False,
    ) -> None:
        self._episodes = EpisodeStatsTracker(
            num_envs=num_envs,
            device=device,
            recent_episodes=recent_episodes,
            collect_episode_deltas=collect_episode_deltas,
        )
        self._env_metrics = MetricBuffer()
        self._reward_terms = TensorMetricWindow({}, default_reduction="mean")

    @torch.no_grad()
    def record_step(
        self,
        *,
        reward: torch.Tensor,
        done: torch.Tensor,
        reward_terms: Mapping[str, torch.Tensor],
        episode_metrics: Mapping[str, EpisodeMetricBatch],
    ) -> None:
        """Consume borrowed diagnostics before reuse, using uncorrected rewards."""
        self._env_metrics.record(episode_metrics)
        self._episodes.record_step(reward, done)
        for name, value in reward_terms.items():
            self._reward_terms.record(name, value.detach().float().mean())

    def reset_episodes(self, env_ids: torch.Tensor | None = None) -> None:
        """Discard unfinished return/length trajectories, retaining report data."""
        self._episodes.reset(env_ids)

    def snapshot_episodes(self) -> EpisodeStats:
        """Read recent return/length observations without consuming deltas."""
        return self._episodes.snapshot()

    def take_episodes(self) -> CompletedEpisodes:
        """Drain completed return/length samples without clearing ongoing lanes."""
        return self._episodes.take_episodes()

    def collect_env(self, gauges: Mapping[str, float]) -> CollectedMetrics:
        """Drain completed environment metrics alongside a latest gauge snapshot."""
        return self._env_metrics.collect(gauges)

    def collect_reward_terms(self) -> dict[str, float]:
        """Drain time means of reward breakdowns independently of episode reports."""
        return self._reward_terms.stats_and_reset()
