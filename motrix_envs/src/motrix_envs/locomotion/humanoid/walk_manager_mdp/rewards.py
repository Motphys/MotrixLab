# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reward terms for the humanoid velocity-tracking task."""

import math

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager import (
    ManagerContext,
    RewardTerm,
    RewardTermCfg,
)
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.math.quaternion import rotate_inverse_components
from motrix_env_core.sim.input import JointValuesBinding
from motrix_env_core.sim.model import InitialJointPositionQuery
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector
from motrix_env_core.sim.terrain import HeightFieldGrid, heightfield_lookup


def _expected_foot_height(phi: torch.Tensor, swing_height: float) -> torch.Tensor:
    """Expected foot height from gait phase using the direct env's Bezier profile (float64, ``(N,)``)."""
    x = (phi.to(torch.float64) + math.pi) / (2.0 * math.pi)
    swing = float(swing_height)
    t = torch.where(x <= 0.5, 2.0 * x, 2.0 * x - 1.0)
    y_start = torch.where(x <= 0.5, 0.0, swing)
    y_end = torch.where(x <= 0.5, swing, 0.0)
    return y_start + (y_end - y_start) * (t**3 + 3.0 * (t**2 * (1.0 - t)))


def penalty_ang_vel_xy_reward(ctx: ManagerContext, base_quat: torch.Tensor, base_ang_vel: torch.Tensor) -> torch.Tensor:
    vx, vy, _ = rotate_inverse_components(base_quat, base_ang_vel)
    walk = ctx.commands["walk"]
    return (vx * vx + vy * vy) * walk.penalty_scale


def penalty_orientation_reward(ctx: ManagerContext, base_quat: torch.Tensor) -> torch.Tensor:
    gravity = base_quat.new_zeros(base_quat.shape[0], 3)
    gravity[:, 2] = -1.0
    gx, gy, _ = rotate_inverse_components(base_quat, gravity)
    walk = ctx.commands["walk"]
    return (gx * gx + gy * gy) * walk.penalty_scale


def penalty_action_rate_reward(ctx: ManagerContext) -> torch.Tensor:
    action = ctx.actions["joint_position"]
    delta = action.current() - action.previous()
    walk = ctx.commands["walk"]
    return (delta * delta).sum(dim=1) * walk.penalty_scale


def feet_phase_reward(
    ctx: ManagerContext,
    swing_height: float,
    feet_phase_sigma: float,
    heightfield: HeightFieldGrid,
    sole_l: torch.Tensor,
    sole_r: torch.Tensor,
) -> torch.Tensor:
    walk = ctx.commands["walk"]
    soles = (sole_l[:, 0], sole_r[:, 0])
    error = None
    for foot in range(2):
        expected = _expected_foot_height(walk.phase[:, foot], swing_height)
        sole = soles[foot]
        ground_z = heightfield_lookup(heightfield, sole[:, 0], sole[:, 1])
        delta = sole[:, 2].to(torch.float64) - ground_z - expected
        error = delta * delta if error is None else error + delta * delta
    return torch.exp(-error / float(feet_phase_sigma)).to(torch.float32)


def pose_reward(
    ctx: ManagerContext, default_joint_angles: torch.Tensor, pose_weights: torch.Tensor, joint_pos: torch.Tensor
) -> torch.Tensor:
    delta = joint_pos - default_joint_angles
    walk = ctx.commands["walk"]
    return ((delta * delta) * pose_weights).sum(dim=1) * walk.penalty_scale


def make_pose_reward_cfg(*, pose_weights: dict[str, float], weight: float) -> FuncRewardCfg:
    """Declare the weighted initial-pose reference before model compilation."""
    if any(value < 0.0 for value in pose_weights.values()):
        raise ValueError("pose_weights must be non-negative")
    joints = JointSelector(entity="robot")
    return FuncRewardCfg(
        func=pose_reward,
        params={
            "default_joint_angles": InitialJointPositionQuery(selection=joints),
            "pose_weights": JointValuesBinding(selection=joints, values=pose_weights),
            "joint_pos": joints.position,
        },
        weight=weight,
    )


def penalty_close_feet_xy_reward(
    ctx: ManagerContext, close_feet_threshold: float, base_quat: torch.Tensor, foot_pos: torch.Tensor
) -> torch.Tensor:
    # Lateral foot separation in the base frame: rotate the world-frame foot
    # delta's XY components (z forced to zero — vertical separation is
    # intentionally ignored) back into the base frame and take its y
    # magnitude. Rotating the world x-axis instead (as a yaw proxy) flips the
    # yaw sign under the inverse rotation and misjudges staggered feet as
    # crossing.
    delta = foot_pos.new_zeros(foot_pos.shape[0], 3)
    delta[:, :2] = foot_pos[:, 0, :2] - foot_pos[:, 1, :2]
    _, lateral, _ = rotate_inverse_components(base_quat, delta)
    walk = ctx.commands["walk"]
    return torch.where(lateral.abs() < close_feet_threshold, walk.penalty_scale, torch.zeros_like(lateral))


@configclass(kw_only=True)
class PenaltyCloseFeetXyRewardCfg(RewardTermCfg):
    """Penalize lateral foot separation below ``close_feet_threshold``."""

    close_feet_threshold: float = 0.15

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        robot = ctx.cfg.scene.objs.robot
        return RewardTerm(
            penalty_close_feet_xy_reward,
            float(self.close_feet_threshold),
            RootLinkSelector(entity="robot").quaternion,
            LinkSelector(entity="robot", names=(robot.left_foot_link_name, robot.right_foot_link_name)).position,
        )


def penalty_feet_ori_reward(
    ctx: ManagerContext, initial_foot_quaternion: torch.Tensor, foot_quat: torch.Tensor
) -> torch.Tensor:
    # foot_quat is (N, F, 4); rotate gravity by each foot's inverse quaternion.
    num_feet = foot_quat.shape[1]
    gravity = foot_quat.new_zeros(*foot_quat.shape[:2], 3)
    gravity[..., 2] = -1.0
    gx, gy, gz = rotate_inverse_components(foot_quat.reshape(-1, 4), gravity.reshape(-1, 3))
    initial_gravity = initial_foot_quaternion.new_zeros(initial_foot_quaternion.shape[0], 3)
    initial_gravity[:, 2] = -1.0
    reference = torch.stack(rotate_inverse_components(initial_foot_quaternion, initial_gravity), dim=-1)
    total = None
    for foot in range(num_feet):
        # Flat layout is lane-major (lane * F + foot): strided slices pick one foot.
        fx = gx[foot::num_feet]
        fy = gy[foot::num_feet]
        fz = gz[foot::num_feet]
        ref = reference[foot]
        cx = fy * ref[2] - fz * ref[1]
        cy = fz * ref[0] - fx * ref[2]
        cz = fx * ref[1] - fy * ref[0]
        norm = torch.sqrt(cx * cx + cy * cy + cz * cz)
        total = norm if total is None else total + norm
    walk = ctx.commands["walk"]
    return total * walk.penalty_scale
