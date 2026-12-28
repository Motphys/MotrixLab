# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Pure numerical rewards for quadruped walk.

Feet are ordered FL, FR, RL, RR. Relative positions use the configured foot
sensor frame; world positions use the contact geoms. History and static anchors
are read-only snapshots owned and advanced by the walk state component.
"""

import math
from typing import Literal

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.sim.terrain import HeightFieldGrid, heightfield_lookup


def _posture_constraint_scale(commands: torch.Tensor) -> torch.Tensor:
    activity = torch.maximum(commands[:, 1].abs(), commands[:, 2].abs())
    progress = ((activity - 0.1) / 0.4).clamp(0.0, 1.0)
    smooth = progress.square() * (3.0 - 2.0 * progress)
    return 1.0 - 0.6 * smooth


def tracking_lin_vel_reward(
    ctx: ManagerContext,
    local_linvel: torch.Tensor,
    sigma: float,
    forward_sigma: float,
    lateral_sigma: float,
) -> torch.Tensor:
    """Anisotropic local velocity tracking; bind fallback sigmas at assembly."""
    commands = ctx.commands["velocity"].command
    error = (commands[:, :2] - local_linvel[:, :2]).square()
    sigma_x = torch.where(commands[:, 0] > 0.0, forward_sigma, sigma)
    return torch.exp(-error[:, 0] / sigma_x - error[:, 1] / lateral_sigma)


def tracking_ang_vel_reward(ctx: ManagerContext, gyro: torch.Tensor, sigma: float) -> torch.Tensor:
    commands = ctx.commands["velocity"].command
    return torch.exp(-(commands[:, 2] - gyro[:, 2]).square() / sigma)


def base_height_reward(
    ctx: ManagerContext,
    base_pos: torch.Tensor,
    heightfield: HeightFieldGrid,
    target: float,
) -> torch.Tensor:
    del ctx
    ground = heightfield_lookup(heightfield, base_pos[:, 0], base_pos[:, 1])
    height = base_pos[:, 2].to(torch.float32) - ground.to(torch.float32)
    return (height - target).square()


def similar_to_default_reward(
    ctx: ManagerContext,
    joint_pos: torch.Tensor,
    default_angles: torch.Tensor,
    standing_threshold: float,
    standing_gain: float,
) -> torch.Tensor:
    commands = ctx.commands["velocity"].command
    standing = torch.linalg.vector_norm(commands, dim=1) < standing_threshold
    gain = 1.0 + (standing_gain - 1.0) * standing
    return (joint_pos - default_angles).abs().sum(dim=1) * gain


def feet_spacing_reward(
    ctx: ManagerContext, default_feet_width: torch.Tensor, tolerance: float, sigma: float
) -> torch.Tensor:
    feet_pos = ctx.commands["velocity"].feet.feet_pos
    commands = ctx.commands["velocity"].command
    widths = torch.stack((feet_pos[:, 0, 1] - feet_pos[:, 1, 1], feet_pos[:, 2, 1] - feet_pos[:, 3, 1]), dim=1)
    excess = ((widths - default_feet_width).abs() - tolerance).clamp(min=0.0)
    return torch.exp(-(excess / sigma).square()).mean(dim=1) * _posture_constraint_scale(commands)


def swing_feet_z_reward(
    ctx: ManagerContext,
    standing_threshold: float,
    base_height_target: float,
    foot_height_reference_offset: float,
    target_foot_height: float,
    height_sigma: float,
    penalty: bool,
    sinusoidal: bool,
    rise_fraction: float,
    plateau_fraction: float,
) -> torch.Tensor:
    feet_pos = ctx.commands["velocity"].feet.feet_pos
    feet_world_pos = ctx.commands["velocity"].feet.feet_world_pos
    feet_contact = ctx.commands["velocity"].feet.feet_contact
    feet_phase = ctx.commands["velocity"].feet_phase
    swing_fraction = ctx.commands["velocity"].swing_fraction
    commands = ctx.commands["velocity"].command
    fraction = swing_fraction[:, None]
    swing_start = 1.0 - fraction
    standing = torch.linalg.vector_norm(commands, dim=1) < standing_threshold
    if penalty:
        expected_contact = (feet_phase < swing_start) | standing[:, None]
        moving = torch.linalg.vector_norm(commands[:, :2], dim=1) > standing_threshold
        error = (feet_world_pos[:, :, 2] - target_foot_height).square()
        return (error * ~expected_contact).sum(dim=1) * (moving & ~standing)
    valid_swing = (feet_phase >= swing_start) & ~feet_contact
    sensor_ground_z = -base_height_target - foot_height_reference_offset
    target_z = sensor_ground_z + target_foot_height
    if sinusoidal:
        progress = ((feet_phase - swing_start) / fraction).clamp(0.0, 1.0)
        descent_start = rise_fraction + plateau_fraction
        rising = 0.5 * (1.0 - torch.cos(math.pi * progress / rise_fraction))
        descending = 0.5 * (1.0 + torch.cos(math.pi * (progress - descent_start) / (1.0 - descent_start)))
        profile = torch.where(progress < rise_fraction, rising, torch.where(progress < descent_start, 1.0, descending))
        target_z = sensor_ground_z + target_foot_height * profile
    error = (feet_pos[:, :, 2] - target_z).square()
    return (torch.exp(-error / height_sigma**2) * valid_swing).mean(dim=1)


def touchdown_velocity_reward(
    ctx: ManagerContext,
    height_threshold: float,
    base_height_target: float,
    foot_height_reference_offset: float,
    speed_sigma: float,
    speed_clip: float,
) -> torch.Tensor:
    feet_pos = ctx.commands["velocity"].feet.feet_pos
    last_feet_pos = ctx.commands["velocity"].feet.last_feet_pos
    height = feet_pos[:, :, 2]
    speed = (height - last_feet_pos[:, :, 2]) / max(ctx.dt, 1e-6)
    ground_z = height_threshold - base_height_target - foot_height_reference_offset
    near_ground = (height < ground_z) & (speed < 0.0)
    normalized = (speed.abs() / speed_sigma).clamp(max=speed_clip)
    return (normalized.square() * near_ground).mean(dim=1)


def contact_reward(ctx: ManagerContext) -> torch.Tensor:
    feet_contact = ctx.commands["velocity"].feet.feet_contact
    feet_phase = ctx.commands["velocity"].feet_phase
    swing_fraction = ctx.commands["velocity"].swing_fraction
    target = feet_phase < (1.0 - swing_fraction[:, None])
    return (feet_contact == target).to(torch.float32).mean(dim=1)


def swing_contact_reward(
    ctx: ManagerContext,
    standing_threshold: float,
    slip_penalty: bool,
    forward_scale: float,
) -> torch.Tensor:
    """Consume already-updated static anchors without mutating any state.

    Before reward evaluation the state owner releases valid anchors on motion
    or liftoff, then latches unanchored standing feet in consecutive stance at
    their current world XY. ``forward_scale=1`` disables directional scaling.
    """
    feet_contact = ctx.commands["velocity"].feet.feet_contact
    last_feet_contact = ctx.commands["velocity"].feet.last_feet_contact
    feet_phase = ctx.commands["velocity"].feet_phase
    swing_fraction = ctx.commands["velocity"].swing_fraction
    feet_world_pos = ctx.commands["velocity"].feet.feet_world_pos
    last_feet_world_pos = ctx.commands["velocity"].feet.last_feet_world_pos
    static_anchor_pos = ctx.commands["velocity"].feet.anchor_pos
    static_anchor_valid = ctx.commands["velocity"].feet.anchor_valid
    commands = ctx.commands["velocity"].command
    fraction = swing_fraction[:, None]
    swing_start = 1.0 - fraction
    is_swing = feet_phase >= swing_start
    swing_contacts = feet_contact & is_swing
    if not slip_penalty:
        return swing_contacts.to(torch.float32).mean(dim=1)
    progress = ((feet_phase - swing_start) / fraction).clamp(0.0, 1.0)
    phase_weight = 2.0 * torch.sin(math.pi * progress).square()
    weighted_contacts = swing_contacts.to(torch.float32) * phase_weight
    consecutive_stance = feet_contact & last_feet_contact & ~is_swing
    displacement = torch.linalg.vector_norm(feet_world_pos[:, :, :2] - last_feet_world_pos[:, :, :2], dim=2)
    speed = displacement / max(ctx.dt, 1e-6)
    stance_motion = (6.0 * speed).clamp(max=4.0) * consecutive_stance
    standing = torch.linalg.vector_norm(commands, dim=1) < standing_threshold
    anchor_error = torch.linalg.vector_norm(feet_world_pos[:, :, :2] - static_anchor_pos, dim=2)
    excess = (anchor_error - 0.001).clamp(min=0.0)
    anchor_penalty = 4.0 * excess / (excess + 0.02)
    anchor_motion = anchor_penalty * static_anchor_valid * standing[:, None] * feet_contact
    stance_motion = torch.maximum(stance_motion, anchor_motion)
    raw = (weighted_contacts + stance_motion).mean(dim=1)
    return raw * (1.0 + (forward_scale - 1.0) * commands[:, 0].clamp(0.0, 1.0))


def flat_orientation_reward(ctx: ManagerContext, upvector: torch.Tensor) -> torch.Tensor:
    del ctx
    return upvector[:, :2].square().sum(dim=1)


def dof_acc_reward(ctx: ManagerContext, joint_vel: torch.Tensor, reduction: Literal["sum", "max"]) -> torch.Tensor:
    last_joint_vel = ctx.commands["velocity"].feet.last_joint_vel
    squared = ((joint_vel - last_joint_vel) / max(ctx.dt, 1e-6)).square()
    return squared.sum(dim=1) if reduction == "sum" else squared.amax(dim=1)


def hip_position_reward(
    ctx: ManagerContext,
    joint_pos: torch.Tensor,
    default_angles: torch.Tensor,
    hip_indices: torch.Tensor,
    tolerance: float,
    sigma: float,
) -> torch.Tensor:
    commands = ctx.commands["velocity"].command
    if hip_indices.numel() == 0:
        return joint_pos.new_zeros(joint_pos.shape[0])
    error = (joint_pos[:, hip_indices] - default_angles[hip_indices]).abs()
    normalized = ((error - tolerance).clamp(min=0.0) / sigma).clamp(max=3.0)
    return normalized.square().mean(dim=1) * _posture_constraint_scale(commands)


def base_com_position_reward(
    ctx: ManagerContext,
    base_com: torch.Tensor,
    default_base_com_forward_offset: torch.Tensor,
    standing_threshold: float,
    tolerance: float,
    sigma: float,
) -> torch.Tensor:
    feet_pos = ctx.commands["velocity"].feet.feet_pos
    commands = ctx.commands["velocity"].command
    offset = base_com[0] - feet_pos[:, :, 0].mean(dim=1)
    target = default_base_com_forward_offset
    standing = torch.linalg.vector_norm(commands, dim=1) < standing_threshold
    upper = target + 0.02 * commands[:, 0].clamp(0.0, 1.0)
    lower = target - 0.025 * (-commands[:, 0]).clamp(0.0, 1.0)
    excess = torch.maximum(offset - upper, lower - offset).clamp(min=0.0)
    excess = torch.where(standing, (offset - target).abs(), excess)
    normalized = (excess - tolerance).clamp(min=0.0) / sigma
    return normalized.square() * torch.where(standing, 1.0, _posture_constraint_scale(commands))


def hip_pos_reward(
    ctx: ManagerContext,
    joint_pos: torch.Tensor,
    default_angles: torch.Tensor,
    hip_indices: torch.Tensor,
) -> torch.Tensor:
    commands = ctx.commands["velocity"].command
    error = joint_pos[:, hip_indices] - default_angles[hip_indices]
    return (0.8 - commands[:, 1].abs()) * error.square().sum(dim=1)


def torques_reward(ctx: ManagerContext, actuator_force: torch.Tensor) -> torch.Tensor:
    """Native actuator-force sensor penalty, not a reconstructed PD estimate."""
    del ctx
    return actuator_force.square().sum(dim=1)


def dof_vel_reward(ctx: ManagerContext, joint_vel: torch.Tensor) -> torch.Tensor:
    del ctx
    return joint_vel.square().sum(dim=1)


def feet_slip_reward(ctx: ManagerContext) -> torch.Tensor:
    """Preserve the original full-XYZ displacement penalty despite its name."""
    feet_world_pos = ctx.commands["velocity"].feet.feet_world_pos
    last_feet_world_pos = ctx.commands["velocity"].feet.last_feet_world_pos
    feet_contact = ctx.commands["velocity"].feet.feet_contact
    velocity = (feet_world_pos - last_feet_world_pos) / max(ctx.dt, 1e-6)
    return (velocity.square().sum(dim=-1) * feet_contact).sum(dim=1)
