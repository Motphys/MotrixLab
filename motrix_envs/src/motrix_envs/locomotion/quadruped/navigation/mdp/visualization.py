# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Step-mode heading-arrow visualization for the quadruped navigation task."""

from collections.abc import Mapping

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.quaternion import get_yaw

# Below this planar speed the velocity direction is dominated by simulation
# noise; the green arrow falls back to the base heading instead of spinning.
_STATIONARY_SPEED = 0.05


def navigation_heading_arrows(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    writes: Mapping[str, torch.Tensor],
    arrow_height: float,
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    base_lin_vel: torch.Tensor,
) -> None:
    """Place the heading arrows on the robot (visualization only, no physics).

    The green arrow points along the actual base linear velocity; the blue
    arrow along the commanded navigation direction. Arrows with no meaningful
    direction of their own rest on the base heading, so the two align exactly
    when the lane is stationary or has reached its target: near standstill
    the raw velocity direction is noise-driven and would spin the green arrow,
    and a reached lane's commanded velocity is zero.
    """
    command = ctx.commands["navigation"]
    root_pos = root_pos[env_ids]
    root_quat = root_quat[env_ids]
    base_lin_vel = base_lin_vel[env_ids]
    position = root_pos.clone()
    position[:, 2] = arrow_height

    speed = torch.linalg.vector_norm(base_lin_vel[:, :2], dim=1)
    velocity_yaw = torch.atan2(base_lin_vel[:, 1], base_lin_vel[:, 0])
    base_yaw = get_yaw(root_quat)
    robot_yaw = torch.where(speed > _STATIONARY_SPEED, velocity_yaw, base_yaw)

    desired_xy = torch.clamp(command.position_error[env_ids], -1.0, 1.0)
    desired_xy = torch.where(command.reached[env_ids][:, None] > 0.5, torch.zeros_like(desired_xy), desired_xy)
    desired_norm = torch.linalg.vector_norm(desired_xy, dim=1)
    desired_yaw = torch.atan2(desired_xy[:, 1], desired_xy[:, 0])
    desired_yaw = torch.where(desired_norm > 1e-6, desired_yaw, base_yaw)

    zeros = torch.zeros_like(robot_yaw)
    writes["robot_pos"][:, 0] = position
    writes["desired_pos"][:, 0] = position
    writes["robot_rot"][:, 0] = torch.stack((zeros, zeros, (robot_yaw * 0.5).sin(), (robot_yaw * 0.5).cos()), dim=-1)
    writes["desired_rot"][:, 0] = torch.stack(
        (zeros, zeros, (desired_yaw * 0.5).sin(), (desired_yaw * 0.5).cos()), dim=-1
    )


__all__ = ["navigation_heading_arrows"]
