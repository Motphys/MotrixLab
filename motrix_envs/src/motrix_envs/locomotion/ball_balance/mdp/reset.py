# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Simulator reset terms for the ball-balance task."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.quaternion import from_euler


def reset_body_pos(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    position: torch.Tensor,
    spawn: torch.Tensor,
    noise_amplitude: torch.Tensor,
    noise_scale: float,
) -> None:
    noise_amplitude = noise_amplitude * noise_scale
    noise = 2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1
    position.copy_(spawn + noise * noise_amplitude)


def reset_body_rot(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    rotation: torch.Tensor,
    noise_amplitude: torch.Tensor,
    noise_scale: float,
) -> None:
    noise_amplitude = noise_amplitude * noise_scale
    angles = (2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1) * noise_amplitude
    quat = from_euler(angles)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    rotation.copy_(quat)


def reset_body_lin_vel(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    linear_velocity: torch.Tensor,
    noise_amplitude: torch.Tensor,
    noise_scale: float,
) -> None:
    noise_amplitude = noise_amplitude * noise_scale
    noise = 2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1
    linear_velocity.copy_(noise * noise_amplitude)


def reset_body_rot_vel(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    angular_velocity: torch.Tensor,
    noise_amplitude: torch.Tensor,
    noise_scale: float,
) -> None:
    noise_amplitude = noise_amplitude * noise_scale
    noise = 2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1
    angular_velocity.copy_(noise * noise_amplitude)


def reset_body_dof_pos(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    writes: Mapping[str, torch.Tensor],
    default_pos: torch.Tensor,
    position_limits: torch.Tensor,
    noise: float,
    noise_scale: float,
) -> None:
    samples = 2 * ctx.rand.uniform((env_ids.numel(), default_pos.shape[0]), device=env_ids.device) - 1
    value = default_pos + samples * (noise * noise_scale)
    writes["position"].copy_(value.clamp(min=position_limits[:, 0], max=position_limits[:, 1]))
    writes["velocity"].zero_()


def _reset_ball(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    position: torch.Tensor,
    linear_velocity: torch.Tensor,
    angular_velocity: torch.Tensor,
    spawn: torch.Tensor,
    noise_amplitude: torch.Tensor,
    velocity_noise_amplitude: torch.Tensor,
    noise_scale: float,
) -> None:
    noise_amplitude = noise_amplitude * noise_scale
    velocity_noise_amplitude = velocity_noise_amplitude * noise_scale
    # Position and velocity draws interleave per axis, so one 6-wide draw is
    # split into even (position) and odd (velocity) slots.
    samples = 2 * ctx.rand.uniform((env_ids.numel(), 6), device=env_ids.device) - 1
    position.copy_(spawn + samples[:, 0::2] * noise_amplitude)
    linear_velocity.copy_(samples[:, 1::2] * velocity_noise_amplitude)
    angular_velocity.zero_()
