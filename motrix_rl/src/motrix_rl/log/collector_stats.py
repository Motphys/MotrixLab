# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Repeatable collector observation snapshots, not incremental sample records."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch

from motrix_rl.console.data import EpisodeWindow
from motrix_rl.log.tensor_window import DeviceEpisodeHistory
from motrix_rl.log.timing import TimingReport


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
    timings: TimingReport


@dataclass(frozen=True)
class CompletedEpisodes:
    """Completed-episode samples consumed once, independent of repeatable snapshots."""

    returns: tuple[float, ...]
    lengths: tuple[int, ...]


@dataclass(frozen=True)
class EpisodeStats:
    """Recent completed-episode means and invocation-local completed count."""

    episodes: int
    mean_return: float | None
    mean_episode_length: float | None


class EpisodeStatsTracker:
    """Own only per-environment episode returns, lengths and completed samples.

    Reset discards unfinished trajectories, not completed samples. Non-CPU
    delta collectors retain owned device batches until snapshot/take_episodes;
    drain regularly. Snapshot-only collectors use a bounded recent window.
    """

    def __init__(
        self,
        *,
        num_envs: int,
        device: torch.device,
        recent_episodes: int = 100,
        collect_episode_deltas: bool = False,
    ) -> None:
        self._returns = torch.zeros(num_envs, device=device)
        self._lengths = torch.zeros(num_envs, device=device, dtype=torch.long)
        self._collect_episode_deltas = collect_episode_deltas
        self._completed_returns: list[float] = []
        self._completed_lengths: list[int] = []
        self._episodes = EpisodeWindow(max_episodes=recent_episodes)
        self._pending_episodes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._defer_episodes = device.type != "cpu" and collect_episode_deltas
        self._device_history = (
            DeviceEpisodeHistory(num_envs, device, recent_episodes)
            if device.type == "cuda" and not collect_episode_deltas
            else None
        )

    @torch.no_grad()
    def record_step(
        self,
        rewards: torch.Tensor,
        episode_done: torch.Tensor,
    ) -> None:
        """Accumulate original rewards and settle completed episode returns/lengths."""
        self._returns.add_(rewards)
        self._lengths.add_(1)
        if self._device_history is not None:
            done = episode_done.bool()
            self._device_history.append(self._returns, self._lengths, done)
            self._returns.masked_fill_(done, 0.0)
            self._lengths.masked_fill_(done, 0)
        elif self._defer_episodes:
            # Dense copies avoid nonzero/boolean indexing, whose dynamic output
            # size synchronizes CUDA. Own the borrowed mask before the next step.
            self._pending_episodes.append((self._returns.clone(), self._lengths.clone(), episode_done.clone()))
            self._returns.masked_fill_(episode_done, 0.0)
            self._lengths.masked_fill_(episode_done, 0)
        else:
            ids = torch.nonzero(episode_done, as_tuple=False).flatten()
            if ids.numel():
                self.add_episodes(self._returns[ids].tolist(), self._lengths[ids].tolist())
                self.reset(ids)

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Discard unfinished statistics on explicit reopen, without recording an episode."""
        if env_ids is None:
            self._returns.zero_()
            self._lengths.zero_()
        else:
            self._returns[env_ids] = 0.0
            self._lengths[env_ids] = 0

    def _drain_episodes(self) -> None:
        pending, self._pending_episodes = self._pending_episodes, []
        if not pending:
            return
        # Transfer dense batches once, then compact on CPU in step/env order.
        returns = torch.stack([batch[0] for batch in pending]).cpu()
        lengths = torch.stack([batch[1] for batch in pending]).cpu()
        done = torch.stack([batch[2] for batch in pending]).cpu()
        self._add_episodes(returns[done].tolist(), lengths[done].tolist())

    def add_episodes(self, returns: Iterable[float], lengths: Iterable[float]) -> None:
        self._drain_episodes()
        self._add_episodes(returns, lengths)

    def _add_episodes(self, returns: Iterable[float], lengths: Iterable[float]) -> None:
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
        self._drain_episodes()
        result = CompletedEpisodes(tuple(self._completed_returns), tuple(self._completed_lengths))
        self._completed_returns.clear()
        self._completed_lengths.clear()
        return result

    def snapshot(self) -> EpisodeStats:
        """Read recent episode observations without consuming delta samples."""
        self._drain_episodes()
        if self._device_history is not None:
            ret, length, count = self._device_history.summary()
            return EpisodeStats(count, ret if count else None, length if count else None)
        episodes = self._episodes.snapshot()
        return EpisodeStats(episodes.episodes, episodes.mean_return, episodes.mean_length)
