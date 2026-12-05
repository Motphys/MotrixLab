# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Step-mode heading-arrow visualization for the quadruped navigation task."""

from collections.abc import Mapping

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventTerm
from motrix_env_core.sim.write import KinematicBodyPositionWrite, KinematicBodyRotationWrite

# Below this planar speed the velocity direction is dominated by simulation
# noise; the green arrow falls back to the base heading instead of spinning.
_STATIONARY_SPEED = 0.05


def navigation_heading_arrows(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    arrow_height: float,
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
    root_pos = ctx.sim["root_pos"][env_ids]
    root_quat = ctx.sim["root_quat"][env_ids]
    base_lin_vel = ctx.sim["base_linvel"][env_ids]
    position = root_pos.clone()
    position[:, 2] = arrow_height

    speed = torch.linalg.vector_norm(base_lin_vel[:, :2], dim=1)
    velocity_yaw = torch.atan2(base_lin_vel[:, 1], base_lin_vel[:, 0])
    # Quaternion is xyzw; this is the standard z-up yaw extraction.
    base_yaw = torch.atan2(
        2.0 * (root_quat[:, 3] * root_quat[:, 2] + root_quat[:, 0] * root_quat[:, 1]),
        1.0 - 2.0 * (root_quat[:, 1] * root_quat[:, 1] + root_quat[:, 2] * root_quat[:, 2]),
    )
    robot_yaw = torch.where(speed > _STATIONARY_SPEED, velocity_yaw, base_yaw)

    desired_xy = torch.clamp(command.position_error[env_ids], -1.0, 1.0)
    desired_xy = torch.where(command.reached[env_ids][:, None] > 0.5, torch.zeros_like(desired_xy), desired_xy)
    desired_norm = torch.linalg.vector_norm(desired_xy, dim=1)
    desired_yaw = torch.atan2(desired_xy[:, 1], desired_xy[:, 0])
    desired_yaw = torch.where(desired_norm > 1e-6, desired_yaw, base_yaw)

    zeros = torch.zeros_like(robot_yaw)
    sim_writes["robot_pos"][:, 0] = position
    sim_writes["desired_pos"][:, 0] = position
    sim_writes["robot_rot"][:, 0] = torch.stack(
        (zeros, zeros, (robot_yaw * 0.5).sin(), (robot_yaw * 0.5).cos()), dim=-1
    )
    sim_writes["desired_rot"][:, 0] = torch.stack(
        (zeros, zeros, (desired_yaw * 0.5).sin(), (desired_yaw * 0.5).cos()), dim=-1
    )


@configclass(kw_only=True)
class NavigationHeadingArrowsCfg(EventCfg):
    """Drive the visualization-only heading-arrow mocaps every control step.

    Merges into the pre-physics write program with the action ctrl writes and
    shares its single simulator crossing per step.
    """

    mode: str = "step"
    arrow_height: float = 0.76

    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            navigation_heading_arrows,
            float(self.arrow_height),
            sim_writes={
                "robot_pos": KinematicBodyPositionWrite(("robot_heading_arrow",)),
                "robot_rot": KinematicBodyRotationWrite(("robot_heading_arrow",)),
                "desired_pos": KinematicBodyPositionWrite(("desired_heading_arrow",)),
                "desired_rot": KinematicBodyRotationWrite(("desired_heading_arrow",)),
            },
        )


__all__ = ["NavigationHeadingArrowsCfg", "navigation_heading_arrows"]
