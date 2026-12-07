# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reward terms for the generic quadruped navigation task."""

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager import RewardTerm, RewardTermCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.math.quaternion import rotate_inverse_components
from motrix_env_core.sim import (
    LinkAngularVelocityQuery,
    LinkLinearVelocityQuery,
    LinkQuaternionQuery,
)


def navigation_approach_reward(ctx: ManagerContext, command_name: str) -> torch.Tensor:
    """Clamped distance improvement against the historical minimum, from the command."""
    return ctx.commands[command_name].approach


def navigation_arrival_reward(ctx: ManagerContext, command_name: str) -> torch.Tensor:
    """One-shot marker for the first frame in which the target is reached."""
    return ctx.commands[command_name].arrival


def navigation_stop_reward(
    ctx: ManagerContext,
    command_name: str,
    base_lin_vel: torch.Tensor,
    base_ang_vel: torch.Tensor,
) -> torch.Tensor:
    """Reward standing still once the target is reached."""
    reached = ctx.commands[command_name].reached > 0.5
    speed_xy = torch.linalg.vector_norm(base_lin_vel[:, :2], dim=1)
    yaw_rate = base_ang_vel[:, 2].abs()
    stop = 2.0 * (0.8 * torch.exp(-((speed_xy / 0.2) ** 2)) + 1.2 * torch.exp(-((yaw_rate / 0.1) ** 4)))
    return torch.where(reached, stop, torch.zeros_like(stop))


@configclass(kw_only=True)
class NavigationStopRewardCfg(RewardTermCfg):
    """Reward low planar speed and yaw rate while the target is reached."""

    command_name: str = "navigation"
    body: str = "robot"

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        link = ctx.model.bodies[self.body].base_link_name
        return RewardTerm(
            navigation_stop_reward,
            self.command_name,
            LinkLinearVelocityQuery(link=link),
            LinkAngularVelocityQuery(link=link),
        )


def penalty_termination_reward(ctx: ManagerContext) -> torch.Tensor:
    """Penalize failure-terminated frames so falling cannot escape persistent penalties."""
    return ctx.terminated.to(torch.float32)


def navigation_distance_reward(ctx: ManagerContext, command_name: str) -> torch.Tensor:
    """Current distance to the target; consume through a negative weight.

    Unlike the approach reward (a progress difference against the historical
    minimum), this potential-style term keeps a live gradient while the robot
    hovers near — but not at — the target, where ``approach`` saturates to
    zero.
    """
    return ctx.commands[command_name].distance


def penalty_lin_vel_z_reward(ctx: ManagerContext, base_lin_vel: torch.Tensor) -> torch.Tensor:
    del ctx
    return base_lin_vel[:, 2] * base_lin_vel[:, 2]


@configclass(kw_only=True)
class PenaltyLinVelZRewardCfg(RewardTermCfg):
    """Penalty on the base's vertical linear velocity."""

    body: str = "robot"

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        link = ctx.model.bodies[self.body].base_link_name
        return RewardTerm(penalty_lin_vel_z_reward, LinkLinearVelocityQuery(link=link))


def penalty_ang_vel_xy_reward(ctx: ManagerContext, base_ang_vel: torch.Tensor) -> torch.Tensor:
    del ctx
    return (base_ang_vel[:, :2] * base_ang_vel[:, :2]).sum(dim=1)


@configclass(kw_only=True)
class PenaltyAngVelXyRewardCfg(RewardTermCfg):
    """Penalty on the base's roll and pitch angular velocity."""

    body: str = "robot"

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        link = ctx.model.bodies[self.body].base_link_name
        return RewardTerm(penalty_ang_vel_xy_reward, LinkAngularVelocityQuery(link=link))


def penalty_orientation_reward(ctx: ManagerContext, base_quat: torch.Tensor) -> torch.Tensor:
    del ctx
    gravity = base_quat.new_zeros(base_quat.shape[0], 3)
    gravity[:, 2] = -1.0
    gx, gy, gz = rotate_inverse_components(base_quat, gravity)
    return gx * gx + gy * gy + (gz + 1.0) * (gz + 1.0)


@configclass(kw_only=True)
class PenaltyOrientationRewardCfg(RewardTermCfg):
    """Penalty on deviation from upright stance via the projected gravity."""

    body: str = "robot"

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        link = ctx.model.bodies[self.body].base_link_name
        return RewardTerm(penalty_orientation_reward, LinkQuaternionQuery(link=link))


def penalty_ctrl_reward(ctx: ManagerContext, ctrl_targets: torch.Tensor) -> torch.Tensor:
    """Penalty on the magnitude of the position-control targets."""
    del ctx
    return (ctrl_targets * ctrl_targets).sum(dim=1)


__all__ = [
    "NavigationStopRewardCfg",
    "PenaltyAngVelXyRewardCfg",
    "PenaltyLinVelZRewardCfg",
    "PenaltyOrientationRewardCfg",
    "navigation_approach_reward",
    "navigation_arrival_reward",
    "navigation_distance_reward",
    "penalty_ctrl_reward",
    "penalty_termination_reward",
]
