# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Robot-only SBTO carrying with reset-time physical parameter randomization."""

from collections.abc import Mapping
from functools import cached_property

import torch
from gymnasium.spaces import Box
from motrix_robots.unitree import UnitreeG129Dof

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg
from motrix_env_core.mdp.action import JointPositionActionCfg, JointPositionActionTerm
from motrix_env_core.mdp.randomization import randomize_link_inertia
from motrix_env_core.sim.model import (
    GeomFrictionQuery,
    JointPositionLimitsQuery,
    LinkCenterOfMassQuery,
    LinkMassQuery,
    SimModelDeclaration,
)
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import GeomFrictionWrite, LinkComWrite, LinkMassWrite, SimWrite
from motrix_envs.locomotion.wbt.cfg import ActionsCfg, EventsCfg, RewardsCfg, TerminationsCfg, make_wbt_events_cfg
from motrix_envs.locomotion.wbt.g1.common import MOTION_DIR, G1WbtEnvCfg

_ROOT_LINK = "pelvis"
_TORSO_LINK = "torso_link"
_FLOOR_GEOM = "floor"

# Inertial links in the SBTO005 G1 scene, in the same order for model reads and writes.
_CARRY_LINKS = (
    _ROOT_LINK,
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "waist_roll_link",
    _TORSO_LINK,
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)


class CarryJointPositionActionTerm(JointPositionActionTerm):
    """Keep the affine targets within 95% of the physical joint range."""

    @cached_property
    def action_space(self) -> Box:
        space = super().action_space
        limits = self.sim["joint_limits"]
        midpoint = limits.mean(dim=-1)
        half_range = (limits[:, 1] - limits[:, 0]) * (0.5 * 0.95)
        self.target_lower = midpoint - half_range
        self.target_upper = midpoint + half_range
        return space

    def _process(self, actions: torch.Tensor) -> None:
        super()._process(actions)
        targets = self.sim["ctrl"]
        targets.copy_(torch.clamp(targets, min=self.target_lower, max=self.target_upper))


@configclass(kw_only=True)
class CarryJointPositionActionCfg(JointPositionActionCfg):
    joints: JointSelector = JointSelector()

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        return {**super().simbinding, "joint_limits": JointPositionLimitsQuery(selection=self.joints)}

    def __call__(self, ctx: BuildContext) -> CarryJointPositionActionTerm:
        return CarryJointPositionActionTerm(self)


def randomize_carry_dynamics(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    nominal_friction: torch.Tensor,
    nominal_mass: torch.Tensor,
    nominal_com: torch.Tensor,
    friction_range: tuple[float, float],
    mass_scale_range: tuple[float, float],
    com_offset: torch.Tensor,
) -> None:
    friction = sim_writes["friction"]
    mass = sim_writes["mass"]
    com = sim_writes["com"]

    friction.copy_(nominal_friction)
    sliding = friction[:, 0, 0]
    friction_min, friction_max = friction_range
    sliding.copy_(friction_min + (friction_max - friction_min) * ctx.rand.uniform_like(sliding))

    mass_scale_min, mass_scale_max = mass_scale_range
    mass_scale = mass_scale_min + (mass_scale_max - mass_scale_min) * ctx.rand.uniform_like(mass)
    mass.copy_(nominal_mass * mass_scale)

    com.copy_(nominal_com + (2.0 * ctx.rand.uniform_like(com) - 1.0) * com_offset)


@configclass
class CarryEventsCfg(EventsCfg):
    carry_dynamics: FuncEventCfg | None = FuncEventCfg(
        func=randomize_carry_dynamics,
        mode="reset",
        params={
            "sim_writes": {
                "friction": GeomFrictionWrite(selection=GeomSelector(entity="floor", names=(_FLOOR_GEOM,))),
                "mass": LinkMassWrite(selection=LinkSelector(names=_CARRY_LINKS, preserve_order=True)),
                "com": LinkComWrite(selection=LinkSelector(names=(_TORSO_LINK,))),
            },
            "nominal_friction": GeomFrictionQuery(selection=GeomSelector(entity="floor", names=(_FLOOR_GEOM,))),
            "nominal_mass": LinkMassQuery(selection=LinkSelector(names=_CARRY_LINKS, preserve_order=True)),
            "nominal_com": LinkCenterOfMassQuery(selection=LinkSelector(names=(_TORSO_LINK,))),
            "friction_range": (0.3, 1.2),
            "mass_scale_range": (0.8, 1.2),
            "com_offset": torch.tensor((0.02, 0.02, 0.02), dtype=torch.float32),
        },
    )
    link_inertia: FuncEventCfg | None = FuncEventCfg(
        func=randomize_link_inertia,
        mode="reset",
        params={
            "output": LinkSelector(names=_CARRY_LINKS, preserve_order=True).write.inertia,
            "nominal": LinkSelector(names=_CARRY_LINKS, preserve_order=True).inertia,
            "log_range": (-0.1, 0.1),
            "shear_range": (-0.05, 0.05),
        },
    )


def joint_position_reward(ctx: ManagerContext, sigma: float, position: torch.Tensor) -> torch.Tensor:
    motion = ctx.commands["motion"]
    error = motion.clip.joint_pos[motion.steps[:, 0]] - position
    return torch.exp(-error.square().mean(dim=-1) / (sigma * sigma))


@configclass
class CarryRewardsCfg(RewardsCfg):
    motion_joint_pos: FuncRewardCfg = FuncRewardCfg(
        func=joint_position_reward,
        weight=2.0,
        params={"sigma": 0.4472, "position": JointSelector().position},
    )


def bad_joint_state(
    ctx: ManagerContext,
    position_margin: float,
    velocity_limit: float,
    position: torch.Tensor,
    velocity: torch.Tensor,
    limits: torch.Tensor,
) -> torch.Tensor:
    violation = torch.maximum(limits[:, 0] - position, position - limits[:, 1]).clamp_min(0).amax(dim=-1)
    speed = velocity.abs().amax(dim=-1)
    ctx.metrics["dof_limit_violation_max"][:, 0] = violation
    ctx.metrics["dof_vel_abs_max"][:, 0] = speed
    return (
        ~torch.isfinite(position).all(dim=-1)
        | ~torch.isfinite(velocity).all(dim=-1)
        | (violation > position_margin)
        | (speed > velocity_limit)
    )


@configclass
class CarryTerminationsCfg(TerminationsCfg):
    bad_joint_state: FuncTerminationCfg = FuncTerminationCfg(
        func=bad_joint_state,
        params={
            "position_margin": 0.5,
            "velocity_limit": 100.0,
            "position": JointSelector().position,
            "velocity": JointSelector().velocity,
            "limits": JointPositionLimitsQuery(selection=JointSelector()),
        },
        metric_names=("dof_limit_violation_max", "dof_vel_abs_max"),
    )


@configclass(kw_only=True)
class Sbto005MassComEnvCfg(G1WbtEnvCfg):
    """Train G1 to track the robot-only SBTO clip under randomized dynamics."""

    max_episode_seconds: float = 495 / 50
    events: CarryEventsCfg = CarryEventsCfg(body_dof_pos=make_wbt_events_cfg(UnitreeG129Dof()).body_dof_pos)
    actions: ActionsCfg = ActionsCfg(
        joint_position=CarryJointPositionActionCfg(action_scales_by_effort_limit_over_p_gain=True)
    )
    rewards: CarryRewardsCfg = CarryRewardsCfg()
    terminations: CarryTerminationsCfg = CarryTerminationsCfg()

    def __post_init__(self, motion_files: tuple[str, ...] | None) -> None:
        super().__post_init__(motion_files)
        joints = JointSelector(names=tuple(self.scene.objs.robot.key_pose.joint_names), preserve_order=True)
        self.actions.joint_position.joints = joints
        self.rewards.motion_joint_pos.params["position"] = joints.position
        self.terminations.bad_joint_state.params.update(
            position=joints.position, velocity=joints.velocity, limits=JointPositionLimitsQuery(selection=joints)
        )
        self.terminations.bad_body_z.body_names = (
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
        )
        self.scene.objs.floor.priority = 2
        self.rewards.motion_global_ref_position_error_exp.weight = 0.5
        self.rewards.motion_relative_body_position_error_exp.weight = 1.0
        self.rewards.action_rate_l2.weight = -0.1

    def for_play(self) -> "Sbto005MassComEnvCfg":
        cfg = super().for_play()
        cfg.events.carry_dynamics = None
        cfg.events.link_inertia = None
        return cfg


@registry.envcfg("g1-29dof-wbt-sbto005")
def make_sbto005_mass_com_cfg() -> Sbto005MassComEnvCfg:
    """Track a robot-only carrying motion with randomized G1 dynamics.

    zh_CN: Unitree G1 空手跟踪搬箱动作，随机化连杆质量和惯量、躯干质心及地面滑动摩擦。
    """
    return Sbto005MassComEnvCfg(motion_files=(str(MOTION_DIR / "sub3_realbox_dummy_hands_robot_only_sbto.npz"),))


registry.env("g1-29dof-wbt-sbto005")(ManagerEnv)
