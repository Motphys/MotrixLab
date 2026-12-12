# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Termination terms for the manager-based ball-balance task."""

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.quaternion import rotate_inverse as rotate_inverse_batch


def bad_base_z_termination(ctx: ManagerContext, robot_base_pos: torch.Tensor, threshold: float) -> torch.Tensor:
    error = robot_base_pos[:, 2]
    ctx.metrics["base_z"][:, 0] = error
    return error < threshold


def bad_orientation_termination(ctx: ManagerContext, base_quat: torch.Tensor, threshold: float) -> torch.Tensor:
    gravity = base_quat.new_zeros(base_quat.shape[0], 3)
    gravity[:, 2] = -1.0
    gravity = rotate_inverse_batch(base_quat, gravity)
    tilt_sq = gravity[:, 0] * gravity[:, 0] + gravity[:, 1] * gravity[:, 1]
    ctx.metrics["base_tilt"][:, 0] = tilt_sq
    return tilt_sq > threshold * threshold


def ball_escaped_termination(
    ctx: ManagerContext, feet_pos: torch.Tensor, ball_pos: torch.Tensor, threshold: float
) -> torch.Tensor:
    mid_x = 0.5 * (feet_pos[:, 0, 0] + feet_pos[:, 1, 0])
    mid_y = 0.5 * (feet_pos[:, 0, 1] + feet_pos[:, 1, 1])
    error_x = ball_pos[:, 0] - mid_x
    error_y = ball_pos[:, 1] - mid_y
    distance_sq = error_x * error_x + error_y * error_y
    ctx.metrics["ball_feet_distance"][:, 0] = distance_sq
    return distance_sq > threshold * threshold
