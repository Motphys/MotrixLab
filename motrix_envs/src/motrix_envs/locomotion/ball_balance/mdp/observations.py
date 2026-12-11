# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Observation terms for the manager-based ball-balance task."""

import torch

from motrix_env_core.manager import (
    ManagerContext,
)
from motrix_env_core.math.quaternion import rotate_inverse as rotate_inverse_batch


def ball_relative_position_obs(
    ctx: ManagerContext, ball_pos: torch.Tensor, robot_base_pos: torch.Tensor, robot_base_quat: torch.Tensor
) -> torch.Tensor:
    relative = ball_pos - robot_base_pos
    return rotate_inverse_batch(robot_base_quat, relative)


def ball_relative_velocity_obs(
    ctx: ManagerContext, robot_base_quat: torch.Tensor, ball_lin_vel: torch.Tensor
) -> torch.Tensor:
    return rotate_inverse_batch(robot_base_quat, ball_lin_vel)
