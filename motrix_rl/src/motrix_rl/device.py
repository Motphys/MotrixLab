# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Default Torch device resolution shared by the RL provider plugins.

CUDA first (identical to the historical behavior), then MPS on Apple
Silicon, then CPU. Explicitly configured devices (``rl_cfg.device``,
``collector_inference_device``) never pass through here.
"""

from __future__ import annotations

import torch


def resolve_default_device() -> torch.device:
    """The trainer device when the configuration leaves it unset."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_training_device(sim_device: torch.device, requested: str | torch.device | None = None) -> torch.device:
    """Respect explicit placement and otherwise colocate a CUDA simulator and learner."""
    if requested:
        return torch.device(requested)
    return sim_device if sim_device.type == "cuda" else resolve_default_device()


def index_cuda_device(device: torch.device, default_index: int | None = None) -> torch.device:
    """Pin an unindexed CUDA placement to the index chosen by its owning process."""
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device() if default_index is None else default_index)
    return device
