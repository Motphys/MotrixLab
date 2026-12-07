# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Observation terms for the humanoid velocity-tracking task."""

import torch

from motrix_env_core.manager.context import ManagerContext


def gait_phase_obs(ctx: ManagerContext, offset: int = 0, size: int = 2) -> torch.Tensor:
    """Read a sin/cos slice of ``[sin_l, sin_r, cos_l, cos_r]`` without advancing it."""
    return ctx.commands["walk"].sin_cos[:, offset : offset + size]
