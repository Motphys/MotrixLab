# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reusable reward terms for manager-based environments."""

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.quaternion import rotate_inverse_components


def alive_reward(ctx: ManagerContext) -> torch.Tensor:
    return torch.ones_like(ctx.env_id, dtype=torch.float32)


def action_rate_reward(ctx: ManagerContext, action_name: str) -> torch.Tensor:
    action = ctx.actions[action_name]
    delta = action.current() - action.previous()
    return (delta * delta).sum(dim=1)


def tracking_lin_vel_xy_reward(
    ctx: ManagerContext,
    sigma: float,
    base_quat: torch.Tensor,
    base_lin_vel: torch.Tensor,
    command_name: str,
) -> torch.Tensor:
    command = ctx.commands[command_name].command
    vx, vy, _ = rotate_inverse_components(base_quat, base_lin_vel)
    error = (command[:, 0] - vx) * (command[:, 0] - vx) + (command[:, 1] - vy) * (command[:, 1] - vy)
    return torch.exp(-error / sigma)


def tracking_ang_vel_z_reward(
    ctx: ManagerContext,
    sigma: float,
    base_quat: torch.Tensor,
    base_ang_vel: torch.Tensor,
    command_name: str,
) -> torch.Tensor:
    command = ctx.commands[command_name].command
    _, _, wz = rotate_inverse_components(base_quat, base_ang_vel)
    error = (command[:, 2] - wz) * (command[:, 2] - wz)
    return torch.exp(-error / sigma)


__all__ = [
    "action_rate_reward",
    "alive_reward",
    "tracking_ang_vel_z_reward",
    "tracking_lin_vel_xy_reward",
]
