# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reusable robot observation terms for manager-based environments."""

from __future__ import annotations

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.quaternion import rotate_inverse


def add_uniform_noise(ctx: ManagerContext, out: torch.Tensor, amplitude: float) -> None:
    """Consume one random value per output component and add scaled uniform noise in place."""
    if amplitude != 0.0:
        out += (ctx.rand.uniform_like(out) * 2.0 - 1.0) * amplitude


def link_position_obs(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
    """Return a single link's world position without copying or transforming it."""
    return position


def link_linear_vel_obs(ctx: ManagerContext, linear_velocity: torch.Tensor) -> torch.Tensor:
    """Return a single link's world linear velocity without copying or transforming it."""
    return linear_velocity


def body_joint_vel_obs(ctx: ManagerContext, dof_vel: torch.Tensor) -> torch.Tensor:
    return dof_vel


def actions_obs(ctx: ManagerContext, action_name: str) -> torch.Tensor:
    return ctx.actions[action_name].current()


def command_obs(ctx: ManagerContext, command_name: str) -> torch.Tensor:
    return ctx.commands[command_name].command


def body_linear_velocity_obs(
    ctx: ManagerContext,
    base_quat: torch.Tensor,
    linear_velocity: torch.Tensor,
) -> torch.Tensor:
    return rotate_inverse(base_quat, linear_velocity)


def body_angular_velocity_obs(
    ctx: ManagerContext,
    base_quat: torch.Tensor,
    angular_velocity: torch.Tensor,
) -> torch.Tensor:
    return rotate_inverse(base_quat, angular_velocity)


def body_projected_gravity_obs(ctx: ManagerContext, base_quat: torch.Tensor) -> torch.Tensor:
    gravity = base_quat.new_zeros((base_quat.shape[0], 3))
    gravity[:, 2] = -1.0
    return rotate_inverse(base_quat, gravity)


def body_joint_pos_rel_obs(
    ctx: ManagerContext,
    joint_pos: torch.Tensor,
    defaults: torch.Tensor,
) -> torch.Tensor:
    return joint_pos - defaults.to(joint_pos.dtype)
