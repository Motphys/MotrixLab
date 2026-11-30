# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Robot-only SBTO carrying with fixed per-environment mass and COM randomization."""

from collections.abc import Mapping

import numpy as np
import torch

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.manager import (
    ManagerContext,
    ManagerEnv,
    ResetTerm,
    ResetTermCfg,
    TerminationTerm,
    TerminationTermCfg,
)
from motrix_env_core.mdp.action import JointPositionActionCfg, JointPositionActionTerm
from motrix_env_core.sim.model import BodyInertiasQuery, BodyMassesQuery, GeomFrictionQuery, LinkCenterOfMassQuery
from motrix_env_core.sim.write import GeomFrictionWrite, LinkComWrite, LinkInertiaWrite, LinkMassWrite
from motrix_envs.locomotion.wbt.cfg import ResetCfg, RewardsCfg, TerminationsCfg
from motrix_envs.locomotion.wbt.g1.common import MOTION_DIR, G1WbtEnvCfg
from motrix_envs.locomotion.wbt.mdp.rewards import JointPositionRewardCfg


class CarryJointPositionActionTerm(JointPositionActionTerm):
    """Keep the affine targets within 95% of the physical joint range."""

    def __init__(self, space, state):
        super().__init__(space, state)
        midpoint = (state.joint_lower + state.joint_upper) * 0.5
        half_range = (state.joint_upper - state.joint_lower) * (0.5 * 0.95)
        self.target_lower = midpoint - half_range
        self.target_upper = midpoint + half_range

    def _process(self, actions: torch.Tensor) -> torch.Tensor:
        return torch.clamp(super()._process(actions), min=self.target_lower, max=self.target_upper)


@configclass(kw_only=True)
class CarryJointPositionActionCfg(JointPositionActionCfg):
    def __call__(self, ctx, actuators) -> CarryJointPositionActionTerm:
        term = super().__call__(ctx, actuators)
        return CarryJointPositionActionTerm(term.action_space, term.state)


def reset_carry_dynamics(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    friction: torch.Tensor,
    mass: torch.Tensor,
    inertia: torch.Tensor,
    com: torch.Tensor,
) -> None:
    # Samples belong to lanes, not episodes. A simulator reset restores defaults,
    # so reapply the same physical parameters for every selected lane.
    sim_writes["friction"][:] = friction[env_ids]
    sim_writes["mass"][:] = mass[env_ids]
    sim_writes["inertia"][:] = inertia[env_ids]
    sim_writes["com"][:] = com[env_ids]


@configclass(kw_only=True)
class CarryDynamicsResetCfg(ResetTermCfg):
    enabled: bool = True
    ground_sliding_friction: tuple[float, float] = (0.3, 1.2)
    link_mass_scale: tuple[float, float] = (0.8, 1.2)
    torso_com_offset: tuple[float, float, float] = (0.02, 0.02, 0.02)

    def __call__(self, ctx) -> ResetTerm:
        model = ctx.model
        masses = model.others["carry_link_masses"]
        selected = torch.nonzero(masses > 0.0).flatten()
        links = tuple(model.bodies["robot"].link_names[i] for i in selected.tolist())
        friction = model.others["carry_floor_friction"].expand(ctx.num_envs, 1, 3).clone()
        mass = masses[selected].expand(ctx.num_envs, -1).clone()
        inertia = model.others["carry_link_inertias"][selected].expand(ctx.num_envs, -1, -1).clone()
        com = model.others["carry_torso_com"].expand(ctx.num_envs, 1, 3).clone()
        if self.enabled:
            # Match the original independent mass/COM streams; floor sampling
            # uses the run seed directly and never changes between episodes.
            floor_rng = np.random.default_rng(ctx.seed)
            mass_seed, com_seed, _ = np.random.SeedSequence(ctx.seed).spawn(3)
            factors = torch.as_tensor(
                np.random.default_rng(mass_seed).uniform(*self.link_mass_scale, size=mass.shape), dtype=mass.dtype
            )
            mass *= factors
            inertia *= factors[..., None]
            friction[:, 0, 0] = torch.as_tensor(
                floor_rng.uniform(*self.ground_sliding_friction, size=ctx.num_envs), dtype=friction.dtype
            )
            amplitude = np.asarray(self.torso_com_offset)
            com += torch.as_tensor(
                np.random.default_rng(com_seed).uniform(-amplitude, amplitude, size=com.shape), dtype=com.dtype
            )
        return ResetTerm(
            reset_carry_dynamics,
            friction,
            mass,
            inertia,
            com,
            writes={
                "friction": GeomFrictionWrite(("floor",)),
                "mass": LinkMassWrite(links),
                "inertia": LinkInertiaWrite(links),
                "com": LinkComWrite(("torso_link",)),
            },
        )


@configclass
class CarryResetCfg(ResetCfg):
    dynamics: CarryDynamicsResetCfg = CarryDynamicsResetCfg()


@configclass
class CarryRewardsCfg(RewardsCfg):
    motion_joint_pos: JointPositionRewardCfg = JointPositionRewardCfg(weight=2.0, sigma=0.4472)


def bad_joint_state(ctx: ManagerContext, position_margin: float, velocity_limit: float) -> torch.Tensor:
    position = ctx.sim["robot_dof_pos"]
    velocity = ctx.sim["robot_dof_vel"]
    action = ctx.actions["joint_position"]
    violation = torch.maximum(action.joint_lower - position, position - action.joint_upper).clamp_min(0).amax(dim=-1)
    speed = velocity.abs().amax(dim=-1)
    ctx.metrics["dof_limit_violation_max"][:, 0] = violation
    ctx.metrics["dof_vel_abs_max"][:, 0] = speed
    return (
        ~torch.isfinite(position).all(dim=-1)
        | ~torch.isfinite(velocity).all(dim=-1)
        | (violation > position_margin)
        | (speed > velocity_limit)
    )


@configclass(kw_only=True)
class CarryJointStateTerminationCfg(TerminationTermCfg):
    position_margin: float = 0.5
    velocity_limit: float = 100.0

    def __call__(self, ctx) -> TerminationTerm:
        return TerminationTerm(
            bad_joint_state,
            self.position_margin,
            self.velocity_limit,
            metric_names=("dof_limit_violation_max", "dof_vel_abs_max"),
        )


@configclass
class CarryTerminationsCfg(TerminationsCfg):
    bad_joint_state: CarryJointStateTerminationCfg = CarryJointStateTerminationCfg()


@configclass(kw_only=True)
class Sbto005MassComEnvCfg(G1WbtEnvCfg):
    """The mass-com recipe from runs_005npz, using the robot-only SBTO clip."""

    max_episode_seconds: float = 495 / 50
    sim_reset: CarryResetCfg = CarryResetCfg()
    rewards: CarryRewardsCfg = CarryRewardsCfg()
    terminations: CarryTerminationsCfg = CarryTerminationsCfg()

    def __post_init__(self, motion_files: tuple[str, ...] | None) -> None:
        super().__post_init__(motion_files)
        self.actions.joint_position = CarryJointPositionActionCfg(
            action_scales_by_effort_limit_over_p_gain=True, action_delay_steps=(0, 0)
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
        body = self.scene.objs.robot.resolved_base_link_name
        self.queries.model.update(
            {
                "carry_floor_friction": GeomFrictionQuery(name="floor"),
                "carry_link_masses": BodyMassesQuery(body=body),
                "carry_link_inertias": BodyInertiasQuery(body=body),
                "carry_torso_com": LinkCenterOfMassQuery(name="torso_link"),
            }
        )

    def for_play(self) -> "Sbto005MassComEnvCfg":
        cfg = super().for_play()
        cfg.sim_reset.dynamics.enabled = False
        return cfg


@registry.envcfg("g1-29dof-wbt-largebox-sbto005-joint-pos-no-delay-mass-com")
def make_sbto005_mass_com_cfg() -> Sbto005MassComEnvCfg:
    """Track a robot-only carrying motion with Unitree G1.

    zh_CN: Unitree G1 空手跟踪搬箱动作，随机化质量、惯量、躯干质心与地面摩擦。
    """
    return Sbto005MassComEnvCfg(motion_files=(str(MOTION_DIR / "sub3_realbox_dummy_hands_robot_only_sbto.npz"),))


registry.env("g1-29dof-wbt-largebox-sbto005-joint-pos-no-delay-mass-com")(ManagerEnv)
