# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compact reset writes and independent quadruped dynamics randomizations."""

from collections.abc import Mapping

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.sim.terrain import HeightFieldGrid, heightfield_lookup


def _uniform(ctx: ManagerContext, like: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return low + (high - low) * ctx.rand.uniform_like(like)


def reset_walk_state(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    initial_position: torch.Tensor,
    initial_quaternion: torch.Tensor,
    default_joint_position: torch.Tensor,
    joint_limits: torch.Tensor,
    heightfield: HeightFieldGrid,
    footprint: torch.Tensor,
    spawn_xy_range: float,
    joint_pos_scale_range: tuple[float, float],
    joint_pos_noise: float,
    joint_vel_noise: float,
    base_lin_vel_noise: torch.Tensor,
    base_ang_vel_noise: torch.Tensor,
    writes: Mapping[str, torch.Tensor],
) -> None:
    """Fill compact rows; ``env_ids`` are original row IDs, never write indices.

    Writes use position/rotation/linear_velocity/angular_velocity and
    joints_position/joints_velocity. Root writes have shape ``(R, 3/4)``;
    pass the singleton-link column view when the simulator Write has one.
    Bind zero noise and unit scales when randomization is disabled. Footprint
    is the precomputed nine XY offsets from (-.25, 0, .25) x (-.15, 0, .15).
    """
    position = writes["position"]
    position[:] = initial_position
    writes["rotation"][:] = initial_quaternion
    linear = writes["linear_velocity"]
    angular = writes["angular_velocity"]
    linear[:] = 0.0
    angular[:] = 0.0
    joint_position = writes["joints_position"]
    joint_velocity = writes["joints_velocity"]
    joint_position[:] = default_joint_position
    joint_velocity[:] = 0.0
    count = default_joint_position.numel()
    selected_position = joint_position[:, -count:]
    selected_velocity = joint_velocity[:, -count:]
    if joint_pos_scale_range != (1.0, 1.0):
        selected_position *= _uniform(ctx, selected_position, *joint_pos_scale_range)
    if joint_pos_noise > 0.0:
        selected_position += _uniform(ctx, selected_position, -joint_pos_noise, joint_pos_noise)
        selected_position.clamp_(min=joint_limits[:, 0], max=joint_limits[:, 1])
    if joint_vel_noise > 0.0:
        selected_velocity += _uniform(ctx, selected_velocity, -joint_vel_noise, joint_vel_noise)
    linear += _uniform(ctx, linear, -1.0, 1.0) * base_lin_vel_noise
    angular += _uniform(ctx, angular, -1.0, 1.0) * base_ang_vel_noise
    if spawn_xy_range > 0.0:
        xy = _uniform(ctx, position[:, :2], -spawn_xy_range, spawn_xy_range)
        samples = xy[:, None, :] + footprint
        ground = heightfield_lookup(heightfield, samples[..., 0].reshape(-1), samples[..., 1].reshape(-1))
        ground = ground.reshape(env_ids.numel(), footprint.shape[0]).amax(dim=1)
        position[:, :2] = xy
        position[:, 2] = initial_position[2] + ground.to(position.dtype)


def randomize_walk_friction(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal: torch.Tensor,
    friction_range: tuple[float, float],
    high_traction_sampling: bool,
    output: torch.Tensor,
) -> None:
    """Replace sliding friction only; preserve nominal torsional/rolling values.

    ``output`` is the compact ``(R, 1, 3)`` ground-geom Write buffer;
    ``nominal`` is the unbatched three-component model friction.
    """
    del env_ids
    output[:, 0] = nominal
    u = ctx.rand.uniform_like(output[:, 0, 0])
    if high_traction_sampling:
        u = torch.sqrt(u)
    low, high = friction_range
    output[:, 0, 0] = low + (high - low) * u


def randomize_walk_base_mass(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal: torch.Tensor,
    scale_range: tuple[float, float],
    offset_range: tuple[float, float],
    output: torch.Tensor,
) -> None:
    """Scale and offset the nominal single base mass, independently per lane."""
    del env_ids
    output[:] = nominal * _uniform(ctx, output, *scale_range) + _uniform(ctx, output, *offset_range)


def push_world_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    velocity_xy: float,
    output: torch.Tensor,
) -> None:
    """Interval event: overwrite world velocity XY and set Z to zero, not add.

    ``output`` is a compact ``(R, 1, 3)`` root linear-velocity Write buffer.
    Scheduling and selected rows belong to the event manager.
    """
    del env_ids
    output[:] = _uniform(ctx, output, -velocity_xy, velocity_xy)
    output[..., 2] = 0.0
