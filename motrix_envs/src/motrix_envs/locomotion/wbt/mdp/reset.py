# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Simulator reset terms for whole-body tracking."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.quaternion import mul


def reset_body_pos(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    writes: Mapping[str, torch.Tensor],
    noise: torch.Tensor,
) -> None:
    motion = ctx.commands["motion"]
    position = writes["position"]
    position[:] = motion.clip.root_body_pos_w[motion.steps[env_ids, 0]]
    # Map unit-interval draws to centered uniform noise in
    # [-scale, +scale) per axis.
    position[:] += (2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1) * noise


def reset_body_rot(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    writes: Mapping[str, torch.Tensor],
    noise: torch.Tensor,
) -> None:
    motion = ctx.commands["motion"]
    rotation = writes["rotation"]
    base_quat = motion.clip.root_body_quat_w[motion.steps[env_ids, 0]]
    samples = (2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1) * noise
    # Euler roll/pitch/yaw noise left-multiplied onto the frame quaternion,
    # renormalized. Trig runs in float64 and rounds to float32 on store; the
    # squared-norm reduction accumulates sequentially in float32 and the
    # square root goes through float64 before rounding back — torch's direct
    # float32 sqrt is 1 ulp off IEEE on CPU for values just below 1. The
    # final divide stays float32.
    roll, pitch, yaw = (samples.double() * 0.5).unbind(dim=-1)
    cr, cp, cy = torch.cos(roll), torch.cos(pitch), torch.cos(yaw)
    sr, sp, sy = torch.sin(roll), torch.sin(pitch), torch.sin(yaw)
    noise_quat = torch.stack(
        (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ),
        dim=-1,
    ).to(torch.float32)
    noisy = mul(noise_quat, base_quat)
    squared = noisy * noisy
    norm_squared = squared[:, 0:1]
    for index in range(1, squared.shape[1]):
        norm_squared = norm_squared + squared[:, index : index + 1]
    norm = torch.sqrt(norm_squared.double()).to(torch.float32)
    rotation[:] = noisy / norm


def reset_body_lin_vel(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    writes: Mapping[str, torch.Tensor],
    noise: torch.Tensor,
) -> None:
    motion = ctx.commands["motion"]
    linear_velocity = writes["linear_velocity"]
    linear_velocity[:] = motion.clip.root_body_lin_vel_w[motion.steps[env_ids, 0]]
    linear_velocity[:] += (2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1) * noise


def reset_body_rot_vel(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    writes: Mapping[str, torch.Tensor],
    noise: torch.Tensor,
) -> None:
    motion = ctx.commands["motion"]
    angular_velocity = writes["angular_velocity"]
    angular_velocity[:] = motion.clip.root_body_ang_vel_w[motion.steps[env_ids, 0]]
    angular_velocity[:] += (2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1) * noise


def reset_body_dof_pos(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    writes: Mapping[str, torch.Tensor],
    noise: float,
    position_limits: torch.Tensor,
) -> None:
    motion = ctx.commands["motion"]
    steps = motion.steps[env_ids, 0]
    position = writes["position"]
    velocity = writes["velocity"]
    position[:] = motion.clip.joint_pos[steps]
    velocity[:] = motion.clip.joint_vel[steps]
    position += (2 * ctx.rand.uniform((env_ids.numel(), position.shape[1]), device=env_ids.device) - 1) * noise
    # clamp has no out= form Dynamo accepts on the arena-backed
    # (non-contiguous) write view; copy_ back instead.
    position.copy_(torch.clamp(position, min=position_limits[:, 0], max=position_limits[:, 1]))
