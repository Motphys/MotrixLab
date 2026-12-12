# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""WBT command-backed reward terms."""

import torch

from motrix_env_core.manager import ManagerContext
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.math.quaternion import rotation_distance
from motrix_env_core.sim.model import JointPositionLimitsQuery
from motrix_env_core.sim.selection.joint import JointSelector


def global_ref_position_reward(ctx: ManagerContext, sigma: float, tracked_body_pos: torch.Tensor) -> torch.Tensor:
    motion = ctx.commands["motion"]
    steps = motion.steps[:, 0]
    error = motion.clip.reference_body_pos_w[steps] - tracked_body_pos[:, motion.reference_index]
    return torch.exp(-torch.sum(error * error, dim=-1) / (sigma * sigma))


def global_ref_orientation_reward(ctx: ManagerContext, sigma: float, tracked_body_quat: torch.Tensor) -> torch.Tensor:
    motion = ctx.commands["motion"]
    steps = motion.steps[:, 0]
    target = motion.clip.reference_body_quat_w[steps]
    quaternion = tracked_body_quat[:, motion.reference_index]
    distance = rotation_distance(target, quaternion)
    return torch.exp(-(distance * distance) / (sigma * sigma))


def relative_body_position_reward(ctx: ManagerContext, sigma: float, tracked_body_pos: torch.Tensor) -> torch.Tensor:
    motion = ctx.commands["motion"]
    diff = motion.target_body_position_relative - tracked_body_pos
    error_sq = torch.sum(diff * diff, dim=(-2, -1)) / diff.shape[-2]
    return torch.exp(-error_sq / (sigma * sigma))


def ee_body_pos_reward(
    ctx: ManagerContext, body_indices: tuple[int, ...], sigma: float, tracked_body_pos: torch.Tensor
) -> torch.Tensor:
    motion = ctx.commands["motion"]
    position = tracked_body_pos
    error = motion.target_body_position_relative[:, body_indices, :] - position[:, body_indices, :]
    error_sq = torch.sum(error * error, dim=(-2, -1)) / len(body_indices)
    return torch.exp(-error_sq / (sigma * sigma))


def relative_body_orientation_reward(
    ctx: ManagerContext, sigma: float, tracked_body_quat: torch.Tensor
) -> torch.Tensor:
    motion = ctx.commands["motion"]
    quaternion = tracked_body_quat
    distance = rotation_distance(motion.target_body_orientation_relative, quaternion)
    error_sq = torch.sum(distance * distance, dim=-1) / quaternion.shape[-2]
    return torch.exp(-error_sq / (sigma * sigma))


def global_body_linear_velocity_reward(
    ctx: ManagerContext, sigma: float, tracked_body_linear_velocity: torch.Tensor
) -> torch.Tensor:
    motion = ctx.commands["motion"]
    steps = motion.steps[:, 0]
    velocity = tracked_body_linear_velocity
    error = motion.clip.tracked_bodies_lin_vel_w[steps] - velocity
    error_sq = torch.sum(error * error, dim=(-2, -1)) / velocity.shape[-2]
    return torch.exp(-error_sq / (sigma * sigma))


def global_body_angular_velocity_reward(
    ctx: ManagerContext, sigma: float, tracked_body_angular_velocity: torch.Tensor
) -> torch.Tensor:
    motion = ctx.commands["motion"]
    steps = motion.steps[:, 0]
    velocity = tracked_body_angular_velocity
    error = motion.clip.tracked_bodies_ang_vel_w[steps] - velocity
    error_sq = torch.sum(error * error, dim=(-2, -1)) / velocity.shape[-2]
    return torch.exp(-error_sq / (sigma * sigma))


def dof_limit_reward(
    ctx: ManagerContext,
    soft_limit: float,
    cap: float,
    position_limits: torch.Tensor,
    robot_dof_pos: torch.Tensor,
) -> torch.Tensor:
    joint_lower, joint_upper = position_limits[:, 0], position_limits[:, 1]
    midpoint = (joint_lower + joint_upper) * 0.5
    half_range = (joint_upper - joint_lower) * 0.5
    violation = torch.abs(robot_dof_pos - midpoint) - half_range * soft_limit
    total = torch.sum(torch.where(violation > 0.0, violation, 0.0), dim=-1)
    return torch.where(total > cap, cap, total)


def make_dof_limit_reward_cfg(*, soft_limit: float, cap: float, weight: float) -> FuncRewardCfg:
    """Declare joint-limit facts on the numerical reward's explicit params."""
    joints = JointSelector(entity="robot")
    return FuncRewardCfg(
        func=dof_limit_reward,
        params={
            "soft_limit": soft_limit,
            "cap": cap,
            "position_limits": JointPositionLimitsQuery(selection=joints),
            "robot_dof_pos": joints.position,
        },
        weight=weight,
    )


def undesired_contacts_reward(
    ctx: ManagerContext, threshold: float, undesired_contact_forces: torch.Tensor
) -> torch.Tensor:
    contact_forces = undesired_contact_forces
    forces = contact_forces[..., :3]
    norm = torch.sqrt(torch.sum(forces * forces, dim=-1))
    return torch.sum((norm > threshold).to(contact_forces.dtype), dim=-1)
