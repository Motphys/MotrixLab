# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""WBT command-backed observation terms."""

import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import RobotCfg
from motrix_env_core.manager import (
    ManagerContext,
    ObservationTermCfg,
    ObsTerm,
)
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.observations import FuncObservationCfg, UniformNoiseCfg
from motrix_env_core.math import quaternion
from motrix_env_core.math.quaternion import relative_orientation, rotate_inverse
from motrix_env_core.sim.input import JointValuesBinding
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector


def motion_joint_obs(ctx: ManagerContext) -> torch.Tensor:
    motion = ctx.commands["motion"]
    steps = motion.steps[:, 0]
    return torch.cat((motion.clip.joint_pos[steps], motion.clip.joint_vel[steps]), dim=-1)


def motion_reference_position_obs(
    ctx: ManagerContext, tracked_body_pos: torch.Tensor, tracked_body_quat: torch.Tensor
) -> torch.Tensor:
    motion = ctx.commands["motion"]
    reference_index = motion.reference_index
    reference_pos = tracked_body_pos[:, reference_index]
    reference_quat = tracked_body_quat[:, reference_index]
    local = rotate_inverse(
        reference_quat,
        motion.clip.reference_body_pos_w[motion.steps[:, 0]] - reference_pos,
    )
    return local


def motion_reference_orientation_obs(ctx: ManagerContext, tracked_body_quat: torch.Tensor) -> torch.Tensor:
    motion = ctx.commands["motion"]
    reference_quat = tracked_body_quat[:, motion.reference_index]
    local = relative_orientation(reference_quat, motion.clip.reference_body_quat_w[motion.steps[:, 0]])
    return local


def robot_body_position_in_reference_frame_obs(
    ctx: ManagerContext, tracked_body_pos: torch.Tensor, tracked_body_quat: torch.Tensor
) -> torch.Tensor:
    motion = ctx.commands["motion"]
    reference_index = motion.reference_index
    reference_pos = tracked_body_pos[:, reference_index]
    local = rotate_inverse(
        tracked_body_quat[:, reference_index][:, None, :],
        tracked_body_pos - reference_pos[:, None, :],
    )
    return local.reshape(local.shape[0], -1)


def robot_body_orientation_obs(ctx: ManagerContext, tracked_body_quat: torch.Tensor) -> torch.Tensor:
    # Bug-compatible with the historical per-lane oracle: body zero writes its
    # 6D matrix over the shared out[:4] inverse-quaternion scratch, and every
    # later body reads those four matrix entries as its reference quaternion.
    # Do not silently repair this alias; migrate the observation contract
    # explicitly.
    reference_quat = tracked_body_quat[:, ctx.commands["motion"].reference_index]
    first = quaternion.matrix6d(quaternion.mul(quaternion.inverse(reference_quat), tracked_body_quat[:, 0, :]))
    rest = quaternion.matrix6d(quaternion.mul(first[:, None, :4], tracked_body_quat[:, 1:, :]))
    return torch.cat((first[:, None, :], rest), dim=1).reshape(tracked_body_quat.shape[0], -1)


def dof_pos_rel_obs(ctx: ManagerContext, reference: torch.Tensor, robot_dof_pos: torch.Tensor) -> torch.Tensor:
    return robot_dof_pos - reference


def make_dof_pos_rel_obs_cfg(
    robot: RobotCfg,
    reference_key_pose: str = "default",
    *,
    noise: UniformNoiseCfg | None = None,
    scale: float = 1.0,
    clip: tuple[float, float] | None = None,
    history_length: int = 0,
    flatten_history_dim: bool = True,
) -> FuncObservationCfg:
    """Bind joint positions and a named reference pose in robot-local joint order."""
    if not isinstance(robot, RobotCfg):
        raise TypeError(f"WBT scene robot must be RobotCfg, got {type(robot).__name__}.")
    robot_name = robot.resolved_base_link_name
    try:
        key_pose = robot.key_pose.poses[reference_key_pose]
    except KeyError as error:
        raise ValueError(
            f"WBT key pose {reference_key_pose!r} is not defined on RobotCfg {robot_name!r}; "
            f"available poses: {sorted(robot.key_pose.poses)}."
        ) from error
    joint_names = tuple(robot.key_pose.joint_names)
    positions = dict(zip(joint_names, key_pose, strict=True))
    selection = JointSelector(entity="robot", names=joint_names)
    return FuncObservationCfg(
        func=dof_pos_rel_obs,
        params={
            "reference": JointValuesBinding(values=positions, selection=selection),
            "robot_dof_pos": selection.position,
        },
        noise=noise,
        scale=scale,
        clip=clip,
        history_length=history_length,
        flatten_history_dim=flatten_history_dim,
    )


def dof_vel_obs(ctx: ManagerContext, robot_dof_vel: torch.Tensor) -> torch.Tensor:
    return robot_dof_vel


@configclass(kw_only=True)
class MotionReferencePositionObsCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        names = ctx.cfg.commands.motion.tracked_body_names
        return ObsTerm(
            motion_reference_position_obs,
            LinkSelector(entity="robot", names=names).position,
            LinkSelector(entity="robot", names=names).quaternion,
        )


@configclass(kw_only=True)
class MotionReferenceOrientationObsCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        names = ctx.cfg.commands.motion.tracked_body_names
        return ObsTerm(motion_reference_orientation_obs, LinkSelector(entity="robot", names=names).quaternion)


@configclass(kw_only=True)
class RobotBodyPositionObsCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        names = ctx.cfg.commands.motion.tracked_body_names
        return ObsTerm(
            robot_body_position_in_reference_frame_obs,
            LinkSelector(entity="robot", names=names).position,
            LinkSelector(entity="robot", names=names).quaternion,
        )


@configclass(kw_only=True)
class RobotBodyOrientationObsCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        names = ctx.cfg.commands.motion.tracked_body_names
        return ObsTerm(robot_body_orientation_obs, LinkSelector(entity="robot", names=names).quaternion)
