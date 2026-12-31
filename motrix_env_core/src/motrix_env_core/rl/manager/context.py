# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import ClassVar

import torch

from motrix_env_core.manager.context import ManagerContext


@dataclass
class RLManagerContext(ManagerContext):
    """Additional transition and episode views available only in the RL workflow."""

    required_observation_groups: ClassVar[tuple[str, ...]] = ("policy",)

    # Termination union of the transition being evaluated. The evaluate
    # kernel writes it before reward terms run, so reward terms read the
    # current transition. During ordinary step(), command ``update`` hooks
    # run before termination evaluation and see the buffer cleared to False
    # by the step lifecycle, not the previous transition's union.
    # Reset hooks run after the full evaluate and read the final value,
    # backing episode-boundary statistics.
    terminated: torch.Tensor
    # Independent timeout union, published alongside terminated before rewards.
    truncated: torch.Tensor
    # Reset hooks see the completed length before episode rows are cleared.
    episode_steps: torch.Tensor
    max_episode_steps: int
    # Read-only mirror of the latest transition's weighted reward total,
    # sharing storage with ``state.reward`` (one tensor from state assembly).
    # The evaluate kernel writes it before the command ``advance`` hooks run,
    # so a hook observes the current step's reward — per-step curriculum
    # accumulators (return-based start sampling) fold it in place.
    reward: torch.Tensor
