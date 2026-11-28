# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Learner-owned observation history for a continuous, ordered collector stream."""

import torch


class _HistoryWindow:
    def __init__(self, length: int) -> None:
        self.length = length
        self._tail: torch.Tensor | None = None

    def append(self, frames: torch.Tensor, dones: torch.Tensor, previous_done: torch.Tensor | None) -> torch.Tensor:
        if self.length == 1:
            return frames
        steps, num_envs, frame_dim = frames.shape
        prefix = self._tail
        if prefix is None:
            # Collection starts at a real episode reset, whose history repeats
            # the actual first sampled frame (including its observation noise).
            prefix = frames[:1].expand(self.length - 1, -1, -1)
        source = torch.cat((prefix, frames), dim=0)
        times = torch.arange(steps, device=frames.device)
        reset_at = torch.zeros((steps, num_envs), dtype=torch.long, device=frames.device)
        if previous_done is not None:
            reset_at[0] = torch.where(previous_done, self.length - 1, 0)
        reset_at[1:] = torch.where(dones[:-1], (times[1:] + self.length - 1)[:, None], 0)
        reset_at = reset_at.cummax(dim=0).values
        indices = times[:, None, None] + torch.arange(self.length, device=frames.device)[None, None, :]
        indices = torch.maximum(indices, reset_at[:, :, None])
        windows = source[indices, torch.arange(num_envs, device=frames.device)[None, :, None]]
        # Keep only an owned tail, never a view retaining a full learner batch.
        self._tail = windows[-1, :, 1:].transpose(0, 1).clone()
        return windows.reshape(steps, num_envs, self.length * frame_dim)


class ChunkHistory:
    """Reconstruct sampled windows across chunks without resampling noise.

    Own one instance per collector stream, starting at environment initialization.
    Consume every chunk in FIFO order, including chunks not used for learning.
    A restarted collector needs a fresh instance; mid-episode attachment and
    skipped chunks are not supported. Ring-slot reuse cannot affect this state.
    """

    def __init__(self, obs_history: int = 1, critic_history: int = 1, critic_uses_policy: bool = False) -> None:
        self._policy = _HistoryWindow(obs_history)
        self._critic = None if critic_uses_policy else _HistoryWindow(critic_history)
        self._previous_done: torch.Tensor | None = None

    def reconstruct(self, batch: dict[str, torch.Tensor]) -> None:
        dones = batch["dones"]
        batch["obs"] = self._policy.append(batch["obs"], dones, self._previous_done)
        if self._critic is None:
            batch["critic_obs"] = batch["obs"]
        else:
            batch["critic_obs"] = self._critic.append(batch["critic_obs"], dones, self._previous_done)
        self._previous_done = dones[-1].clone()
