# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Simulator reset term for the generic quadruped navigation task."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventTerm
from motrix_env_core.sim.write import (
    BodyAngularVelocityWrite,
    BodyLinearVelocityWrite,
    BodyPositionWrite,
    BodyRotationWrite,
    JointPositionWrite,
    JointVelocityWrite,
    KinematicBodyPositionWrite,
    KinematicBodyRotationWrite,
)


@dataclass(frozen=True, slots=True)
class NavigationResetParams:
    """Static reset parameters read from the compiled model.

    Attributes:
        default_joint_angles: Nominal joint angles written at reset, ``(A,)``.
        init_base_quat: Default base orientation ``(x, y, z, w)``.
        init_base_z: Default base height in meters.
    """

    default_joint_angles: torch.Tensor
    init_base_quat: torch.Tensor
    init_base_z: float


def reset_navigation_state(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    params: NavigationResetParams,
) -> None:
    """Place the base at the spawn pair sampled by the navigation command.

    Runs after the command ``reset`` hook, so each lane's ``spawn_xy`` is the
    world position its target offset was sampled against. Compact-write
    semantics: ``sim_writes`` rows align with ``env_ids``.
    """
    spawn = ctx.commands["navigation"].spawn_xy[env_ids]
    position = sim_writes["position"][:, 0, :3]
    position[:, 0] = spawn[:, 0]
    position[:, 1] = spawn[:, 1]
    position[:, 2] = params.init_base_z
    sim_writes["rotation"][:, 0] = params.init_base_quat
    sim_writes["linear_velocity"][:, 0] = 0.0
    sim_writes["angular_velocity"][:, 0] = 0.0
    sim_writes["joints_position"][:] = params.default_joint_angles
    sim_writes["joints_velocity"][:] = 0.0
    # Visualization-only mocap marker: place the target arrow on the lane's
    # sampled target pose (x, y at ground level, rotated to the target yaw).
    target = ctx.commands["navigation"].target[env_ids]
    marker_pos = sim_writes["target_pos"][:, 0, :3]
    marker_pos[:, 0] = target[:, 0]
    marker_pos[:, 1] = target[:, 1]
    marker_pos[:, 2] = 0.05
    yaw_half = target[:, 2] * 0.5
    zeros = torch.zeros_like(yaw_half)
    sim_writes["target_rot"][:, 0] = torch.stack((zeros, zeros, yaw_half.sin(), yaw_half.cos()), dim=-1)


@configclass(kw_only=True)
class NavigationStateResetCfg(EventCfg):
    """Reset the floating base to the command-sampled spawn pose, joints to default."""

    mode: str = "reset"

    body: str = "robot"

    def __call__(self, ctx: BuildContext) -> EventTerm:
        body = ctx.model.bodies[self.body]
        base_link = body.base_link_name
        writes = {
            "position": BodyPositionWrite((base_link,)),
            "rotation": BodyRotationWrite((base_link,)),
            "linear_velocity": BodyLinearVelocityWrite((base_link,)),
            "angular_velocity": BodyAngularVelocityWrite((base_link,)),
            "joints_position": JointPositionWrite(body.joint_names),
            "joints_velocity": JointVelocityWrite(body.joint_names),
            "target_pos": KinematicBodyPositionWrite(("target_marker",)),
            "target_rot": KinematicBodyRotationWrite(("target_marker",)),
        }
        params = NavigationResetParams(
            default_joint_angles=body.init_joint_pos.contiguous(),
            init_base_quat=body.init_base_quat,
            init_base_z=float(body.init_base_position[2]),
        )
        return EventTerm(reset_navigation_state, params, sim_writes=writes, mode=self.mode)


__all__ = ["NavigationStateResetCfg"]
