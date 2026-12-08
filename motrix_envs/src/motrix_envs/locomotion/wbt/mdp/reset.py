# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Simulator reset terms for whole-body tracking."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventTerm
from motrix_env_core.math.quaternion import mul
from motrix_env_core.sim import (
    BodyAngularVelocityWrite,
    BodyLinearVelocityWrite,
    BodyPositionWrite,
    BodyRotationWrite,
    JointPositionWrite,
    JointVelocityWrite,
)


def _reset_body_pos(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    noise_amplitude: torch.Tensor,
) -> None:
    motion = ctx.commands["motion"]
    position = sim_writes["position"]
    position[:, 0, :] = motion.clip.root_body_pos_w[motion.steps[env_ids, 0]]
    # Map unit-interval draws to centered uniform noise in
    # [-scale, +scale) per axis.
    position[:, 0, :] += (2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1) * noise_amplitude


@configclass(kw_only=True)
class BodyPosResetCfg(EventCfg):
    """Reset floating-body world position from the WBT motion."""

    mode: str = "reset"

    noise: tuple[float, float, float] = (0.05, 0.05, 0.01)
    noise_scale: float = 1.0

    def __call__(self, ctx: BuildContext) -> EventTerm:
        body = ctx.cfg.scene.objs.robot.resolved_base_link_name
        amplitude = torch.tensor(self.noise, dtype=torch.float32) * torch.tensor(self.noise_scale, dtype=torch.float32)
        return EventTerm(
            _reset_body_pos,
            amplitude,
            mode=self.mode,
            sim_writes={"position": BodyPositionWrite((body,))},
        )


def _reset_body_rot(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    noise_amplitude: torch.Tensor,
) -> None:
    motion = ctx.commands["motion"]
    rotation = sim_writes["rotation"]
    base_quat = motion.clip.root_body_quat_w[motion.steps[env_ids, 0]]
    samples = (2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1) * noise_amplitude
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
    rotation[:, 0, :] = noisy / norm


@configclass(kw_only=True)
class BodyRotResetCfg(EventCfg):
    """Reset floating-body world rotation from the WBT motion."""

    mode: str = "reset"

    noise: tuple[float, float, float] = (0.1, 0.1, 0.2)
    noise_scale: float = 1.0

    def __call__(self, ctx: BuildContext) -> EventTerm:
        body = ctx.cfg.scene.objs.robot.resolved_base_link_name
        amplitude = torch.tensor(self.noise, dtype=torch.float32) * torch.tensor(self.noise_scale, dtype=torch.float32)
        return EventTerm(
            _reset_body_rot,
            amplitude,
            mode=self.mode,
            sim_writes={"rotation": BodyRotationWrite((body,))},
        )


def _reset_body_lin_vel(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    noise_amplitude: torch.Tensor,
) -> None:
    motion = ctx.commands["motion"]
    linear_velocity = sim_writes["linear_velocity"]
    linear_velocity[:, 0, :] = motion.clip.root_body_lin_vel_w[motion.steps[env_ids, 0]]
    linear_velocity[:, 0, :] += (
        2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1
    ) * noise_amplitude


@configclass(kw_only=True)
class BodyLinVelResetCfg(EventCfg):
    """Reset floating-body world linear velocity from the WBT motion."""

    mode: str = "reset"

    noise: tuple[float, float, float] = (0.5, 0.5, 0.2)
    noise_scale: float = 1.0

    def __call__(self, ctx: BuildContext) -> EventTerm:
        body = ctx.cfg.scene.objs.robot.resolved_base_link_name
        amplitude = torch.tensor(self.noise, dtype=torch.float32) * torch.tensor(self.noise_scale, dtype=torch.float32)
        return EventTerm(
            _reset_body_lin_vel,
            amplitude,
            mode=self.mode,
            sim_writes={"linear_velocity": BodyLinearVelocityWrite((body,))},
        )


def _reset_body_rot_vel(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    noise_amplitude: torch.Tensor,
) -> None:
    motion = ctx.commands["motion"]
    angular_velocity = sim_writes["angular_velocity"]
    angular_velocity[:, 0, :] = motion.clip.root_body_ang_vel_w[motion.steps[env_ids, 0]]
    angular_velocity[:, 0, :] += (
        2 * ctx.rand.uniform((env_ids.numel(), 3), device=env_ids.device) - 1
    ) * noise_amplitude


@configclass(kw_only=True)
class BodyRotVelResetCfg(EventCfg):
    """Reset floating-body world angular velocity from the WBT motion."""

    mode: str = "reset"

    noise: tuple[float, float, float] = (0.52, 0.52, 0.78)
    noise_scale: float = 1.0

    def __call__(self, ctx: BuildContext) -> EventTerm:
        body = ctx.cfg.scene.objs.robot.resolved_base_link_name
        amplitude = torch.tensor(self.noise, dtype=torch.float32) * torch.tensor(self.noise_scale, dtype=torch.float32)
        return EventTerm(
            _reset_body_rot_vel,
            amplitude,
            mode=self.mode,
            sim_writes={"angular_velocity": BodyAngularVelocityWrite((body,))},
        )


def _reset_body_dof_pos(
    ctx: ManagerContext, env_ids: torch.Tensor, sim_writes: Mapping[str, torch.Tensor], noise_scale: float
) -> None:
    motion = ctx.commands["motion"]
    steps = motion.steps[env_ids, 0]
    position = sim_writes["position"]
    velocity = sim_writes["velocity"]
    position[:] = motion.clip.joint_pos[steps]
    velocity[:] = motion.clip.joint_vel[steps]
    action = ctx.actions["joint_position"]
    position += (2 * ctx.rand.uniform((env_ids.numel(), position.shape[1]), device=env_ids.device) - 1) * noise_scale
    # clamp has no out= form Dynamo accepts on the arena-backed
    # (non-contiguous) write view; copy_ back instead.
    position.copy_(torch.clamp(position, min=action.joint_lower, max=action.joint_upper))


@configclass(kw_only=True)
class BodyDofPosResetCfg(EventCfg):
    """Reset articulated DOF position and velocity from the WBT motion."""

    mode: str = "reset"

    noise: float = 0.1
    noise_scale: float = 1.0

    def __call__(self, ctx: BuildContext) -> EventTerm:
        joints = ctx.cfg.commands.motion.joint_names
        return EventTerm(
            _reset_body_dof_pos,
            float(self.noise * self.noise_scale),
            mode=self.mode,
            sim_writes={"position": JointPositionWrite(joints), "velocity": JointVelocityWrite(joints)},
        )
