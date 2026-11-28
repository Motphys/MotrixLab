# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Lossless windows from actual sampled frames, a chunk prefix and episode ends."""

import torch


def reconstruct_history(frames: torch.Tensor, prefix: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
    """Rebuild time-major flat windows without drawing observation noise.

    ``prefix`` contains the first input window's actual oldest H-1 frames,
    including its initial padding. ``dones[t]`` resets the *next* input window;
    the environment contract repeats that next window's actual newest frame.
    All inputs must already be privately owned by the learner.
    """
    steps, num_envs, frame_dim = frames.shape
    history = prefix.shape[0] + 1
    source = torch.cat((prefix, frames), dim=0)
    times = torch.arange(steps, device=frames.device)
    # Prefix index zero is the oldest retained frame. Reset frame r lives at
    # source index r+H-1 and replaces all earlier entries in that lane's window.
    reset_at = torch.zeros((steps, num_envs), dtype=torch.long, device=frames.device)
    reset_at[1:] = torch.where(dones[:-1], (times[1:] + history - 1)[:, None], 0)
    reset_at = reset_at.cummax(dim=0).values
    indices = times[:, None, None] + torch.arange(history, device=frames.device)[None, None, :]
    indices = torch.maximum(indices, reset_at[:, :, None])
    windows = source[indices, torch.arange(num_envs, device=frames.device)[None, :, None]]
    return windows.reshape(steps, num_envs, history * frame_dim)
