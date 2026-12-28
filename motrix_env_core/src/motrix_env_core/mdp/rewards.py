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


def lin_vel_z_reward(ctx: ManagerContext, linear_velocity: torch.Tensor) -> torch.Tensor:
    """Squared vertical velocity in the frame supplied by the caller."""
    return linear_velocity[:, 2].square()


def ang_vel_xy_reward(ctx: ManagerContext, angular_velocity: torch.Tensor) -> torch.Tensor:
    """Squared roll/pitch rates in the frame supplied by the caller."""
    return angular_velocity[:, :2].square().sum(dim=1)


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


def dof_limit_reward(
    ctx: ManagerContext,
    soft_limit: float,
    cap: float,
    position_limits: torch.Tensor,
    robot_dof_pos: torch.Tensor,
) -> torch.Tensor:
    """Sum joint-position excursions beyond soft limits, capped per environment."""
    joint_lower, joint_upper = position_limits[:, 0], position_limits[:, 1]
    midpoint = (joint_lower + joint_upper) * 0.5
    half_range = (joint_upper - joint_lower) * 0.5
    violation = torch.abs(robot_dof_pos - midpoint) - half_range * soft_limit
    total = torch.sum(torch.where(violation > 0.0, violation, 0.0), dim=-1)
    return torch.where(total > cap, cap, total)


def undesired_contacts_reward(
    ctx: ManagerContext, threshold: float, undesired_contact_forces: torch.Tensor
) -> torch.Tensor:
    """Count selected contacts whose linear-force norm strictly exceeds the threshold."""
    contact_forces = undesired_contact_forces
    forces = contact_forces[..., :3]
    norm = torch.sqrt(torch.sum(forces * forces, dim=-1))
    return torch.sum((norm > threshold).to(contact_forces.dtype), dim=-1)


__all__ = [
    "action_rate_reward",
    "alive_reward",
    "ang_vel_xy_reward",
    "lin_vel_z_reward",
    "dof_limit_reward",
    "undesired_contacts_reward",
    "tracking_ang_vel_z_reward",
    "tracking_lin_vel_xy_reward",
]
