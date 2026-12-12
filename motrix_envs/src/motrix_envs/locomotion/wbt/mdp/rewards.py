# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""WBT command-backed reward terms."""

import torch

from motrix_env_core.manager import ManagerContext
from motrix_env_core.math.quaternion import rotation_distance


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
