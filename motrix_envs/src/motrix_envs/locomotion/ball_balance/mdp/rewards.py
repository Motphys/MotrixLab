# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reward terms for the manager-based ball-balance task."""

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager import ManagerContext, RewardTerm, RewardTermCfg
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.math.quaternion import rotate_inverse as rotate_inverse_batch
from motrix_env_core.sim.input import JointValuesBinding
from motrix_env_core.sim.selection.joint import JointSelector


def upright_reward(ctx: ManagerContext, base_quat: torch.Tensor, sigma: float) -> torch.Tensor:
    gravity = base_quat.new_zeros(base_quat.shape[0], 3)
    gravity[:, 2] = -1.0
    gravity = rotate_inverse_batch(base_quat, gravity)
    error_sq = gravity[:, 0] * gravity[:, 0] + gravity[:, 1] * gravity[:, 1]
    aligned = gravity[:, 2] + 1.0
    error_sq += aligned * aligned
    return torch.exp(-error_sq / (sigma * sigma))


def base_height_reward(
    ctx: ManagerContext, robot_base_pos: torch.Tensor, target_z: float, sigma: float
) -> torch.Tensor:
    error = robot_base_pos[:, 2] - target_z
    return torch.exp(-(error * error) / (sigma * sigma))


def ball_under_feet_reward(
    ctx: ManagerContext, feet_pos: torch.Tensor, ball_pos: torch.Tensor, sigma: float
) -> torch.Tensor:
    mid_x = 0.5 * (feet_pos[:, 0, 0] + feet_pos[:, 1, 0])
    mid_y = 0.5 * (feet_pos[:, 0, 1] + feet_pos[:, 1, 1])
    error_x = ball_pos[:, 0] - mid_x
    error_y = ball_pos[:, 1] - mid_y
    error_sq = error_x * error_x + error_y * error_y
    return torch.exp(-error_sq / (sigma * sigma))


def dof_default_reward(
    ctx: ManagerContext, robot_dof_pos: torch.Tensor, reference: torch.Tensor, sigma: float
) -> torch.Tensor:
    error = robot_dof_pos - reference
    error_sq = (error * error).sum(dim=1) / error.shape[1]
    return torch.exp(-error_sq / (sigma * sigma))


@configclass(kw_only=True)
class DofDefaultRewardCfg(RewardTermCfg):
    """Reward staying close to the default posture."""

    sigma: float

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        robot = ctx.cfg.scene.objs.robot
        joint_names = tuple(robot.key_pose.joint_names)
        selection = JointSelector(entity="robot", names=joint_names)
        reference = JointValuesBinding(
            selection=selection,
            values=dict(zip(joint_names, robot.key_pose.poses["default"], strict=True)),
        )
        return RewardTerm(dof_default_reward, selection.position, reference, float(self.sigma))
