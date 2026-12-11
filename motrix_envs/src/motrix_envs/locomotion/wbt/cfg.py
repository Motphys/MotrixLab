# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Manager-based configuration for whole-body tracking tasks."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import field

import torch
from omegaconf import MISSING

from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import RobotCfg
from motrix_env_core.manager import (
    ManagerActionsCfg,
    ManagerBasedEnvCfg,
    ManagerCommandsCfg,
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ManagerRewardsCfg,
    ManagerTerminationsCfg,
)
from motrix_env_core.manager.events import FuncEventCfg, ManagerEventsCfg
from motrix_env_core.manager.observations import FuncObservationCfg, ObservationTermCfg, UniformNoiseCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.mdp.observations import (
    actions_obs,
    body_angular_velocity_obs,
    body_linear_velocity_obs,
)
from motrix_env_core.mdp.rewards import action_rate_reward
from motrix_env_core.sim.model import JointPositionLimitsQuery
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import RootLinkSelector
from motrix_envs.locomotion.wbt.mdp.command import (
    WbtMotionCommandCfg,
)
from motrix_envs.locomotion.wbt.mdp.observations import (
    MotionReferenceOrientationObsCfg,
    MotionReferencePositionObsCfg,
    RobotBodyOrientationObsCfg,
    RobotBodyPositionObsCfg,
    dof_vel_obs,
    make_dof_pos_rel_obs_cfg,
    motion_joint_obs,
)
from motrix_envs.locomotion.wbt.mdp.reset import (
    reset_body_dof_pos,
    reset_body_lin_vel,
    reset_body_pos,
    reset_body_rot,
    reset_body_rot_vel,
)
from motrix_envs.locomotion.wbt.mdp.rewards import (
    GlobalBodyAngularVelocityRewardCfg,
    GlobalBodyLinearVelocityRewardCfg,
    GlobalRefOrientationRewardCfg,
    GlobalRefPositionRewardCfg,
    RelativeBodyOrientationRewardCfg,
    RelativeBodyPositionRewardCfg,
    UndesiredContactsRewardCfg,
    make_dof_limit_reward_cfg,
)
from motrix_envs.locomotion.wbt.mdp.terminations import (
    BadBodyZTerminationCfg,
    BadRefOrientationTerminationCfg,
    BadRefZTerminationCfg,
)


@configclass
class ActionsCfg(ManagerActionsCfg):
    """Typed action terms for WBT."""

    joint_position: JointPositionActionCfg = JointPositionActionCfg(
        action_scales_by_effort_limit_over_p_gain=True,
    )


@configclass
class CommandsCfg(ManagerCommandsCfg):
    """Typed command terms for WBT."""

    motion: WbtMotionCommandCfg = MISSING


@configclass
class RewardsCfg(ManagerRewardsCfg):
    motion_global_ref_position_error_exp: GlobalRefPositionRewardCfg = GlobalRefPositionRewardCfg(
        weight=1.0,
        sigma=0.3,
    )
    motion_global_ref_orientation_error_exp: GlobalRefOrientationRewardCfg = GlobalRefOrientationRewardCfg(
        weight=0.5,
        sigma=0.4,
    )
    motion_relative_body_position_error_exp: RelativeBodyPositionRewardCfg = RelativeBodyPositionRewardCfg(
        weight=2.0,
        sigma=0.3,
    )
    motion_relative_body_orientation_error_exp: RelativeBodyOrientationRewardCfg = RelativeBodyOrientationRewardCfg(
        weight=1.0,
        sigma=0.4,
    )
    motion_global_body_lin_vel: GlobalBodyLinearVelocityRewardCfg = GlobalBodyLinearVelocityRewardCfg(
        weight=1.0,
        sigma=1.0,
    )
    motion_global_body_ang_vel: GlobalBodyAngularVelocityRewardCfg = GlobalBodyAngularVelocityRewardCfg(
        weight=1.0,
        sigma=3.14,
    )
    action_rate_l2: FuncRewardCfg = FuncRewardCfg(
        func=action_rate_reward, params={"action_name": "joint_position"}, weight=-1.0
    )
    limits_dof_pos: FuncRewardCfg = make_dof_limit_reward_cfg(
        weight=-10.0,
        soft_limit=0.9,
        # Diverges from Holosoma: Motrix NP can let an unstable joint state move far
        # beyond hard limits; cap this raw term so one exploded env cannot dominate Q targets.
        cap=5.0,
    )
    undesired_contacts: UndesiredContactsRewardCfg = UndesiredContactsRewardCfg(
        weight=-0.1,
        threshold=1.0,
    )


@configclass
class TerminationsCfg(ManagerTerminationsCfg):
    bad_ref_z: BadRefZTerminationCfg = BadRefZTerminationCfg(threshold=0.5)
    bad_ref_ori: BadRefOrientationTerminationCfg = BadRefOrientationTerminationCfg(threshold=0.8)
    bad_body_z: BadBodyZTerminationCfg = BadBodyZTerminationCfg(threshold=0.25)


@configclass(kw_only=True)
class ObservationsCfg(ManagerObservationsCfg):
    """Typed observation groups for WBT."""

    @configclass(kw_only=True)
    class PolicyCfg(ManagerObservationGroupCfg):
        """Policy observation group for WBT.

        Robot-scoped terms read the standard robot sim-query inputs; the dof-pos
        reference pose comes from the robot's ``RobotCfg.key_pose``.
        """

        enable_corruption: bool = True

        terms: dict[str, ObservationTermCfg | None] = field(kw_only=True)

    @configclass(kw_only=True)
    class ValueCfg(ManagerObservationGroupCfg):
        """Value (critic) observation group for WBT.

        Robot-scoped terms read the standard robot sim-query inputs; the dof-pos
        reference pose comes from the robot's ``RobotCfg.key_pose``.
        """

        terms: dict[str, ObservationTermCfg | None] = field(kw_only=True)

    policy: PolicyCfg
    value: ValueCfg


def make_wbt_observations_cfg(robot: RobotCfg) -> ObservationsCfg:
    """Assemble complete observation groups in the robot's key-pose joint order."""
    velocity = JointSelector(entity="robot", names=tuple(robot.key_pose.joint_names)).velocity
    return ObservationsCfg(
        policy=ObservationsCfg.PolicyCfg(
            terms={
                "motion_joint": FuncObservationCfg(func=motion_joint_obs),
                "motion_ref_ori_b": MotionReferenceOrientationObsCfg(noise=UniformNoiseCfg(amplitude=0.05)),
                "base_ang_vel": FuncObservationCfg(
                    func=body_angular_velocity_obs,
                    params={
                        "base_quat": RootLinkSelector("robot").quaternion,
                        "angular_velocity": RootLinkSelector("robot").angular_velocity,
                    },
                    noise=UniformNoiseCfg(amplitude=0.2),
                ),
                "dof_pos": make_dof_pos_rel_obs_cfg(robot, noise=UniformNoiseCfg(amplitude=0.01)),
                "dof_vel": FuncObservationCfg(
                    func=dof_vel_obs,
                    params={"robot_dof_vel": velocity},
                    noise=UniformNoiseCfg(amplitude=0.5),
                ),
                "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
            },
        ),
        value=ObservationsCfg.ValueCfg(
            terms={
                "motion_joint": FuncObservationCfg(func=motion_joint_obs),
                "motion_ref_pos_b": MotionReferencePositionObsCfg(),
                "motion_ref_ori_b": MotionReferenceOrientationObsCfg(),
                "robot_body_pos_b": RobotBodyPositionObsCfg(),
                "robot_body_ori_b": RobotBodyOrientationObsCfg(),
                "base_lin_vel": FuncObservationCfg(
                    func=body_linear_velocity_obs,
                    params={
                        "base_quat": RootLinkSelector("robot").quaternion,
                        "linear_velocity": RootLinkSelector("robot").linear_velocity,
                    },
                ),
                "base_ang_vel": FuncObservationCfg(
                    func=body_angular_velocity_obs,
                    params={
                        "base_quat": RootLinkSelector("robot").quaternion,
                        "angular_velocity": RootLinkSelector("robot").angular_velocity,
                    },
                ),
                "dof_pos": make_dof_pos_rel_obs_cfg(robot),
                "dof_vel": FuncObservationCfg(func=dof_vel_obs, params={"robot_dof_vel": velocity}),
                "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
            },
        ),
    )


@configclass(kw_only=True)
class EventsCfg(ManagerEventsCfg):
    """Typed reset terms for WBT."""

    body_pos: FuncEventCfg = FuncEventCfg(
        func=reset_body_pos,
        mode="reset",
        params={
            "writes": {"position": BodySelector("robot").write.position},
            "noise": torch.tensor((0.05, 0.05, 0.01), dtype=torch.float32),
        },
    )
    body_rot: FuncEventCfg = FuncEventCfg(
        func=reset_body_rot,
        mode="reset",
        params={
            "writes": {"rotation": BodySelector("robot").write.quaternion},
            "noise": torch.tensor((0.1, 0.1, 0.2), dtype=torch.float32),
        },
    )
    body_lin_vel: FuncEventCfg = FuncEventCfg(
        func=reset_body_lin_vel,
        mode="reset",
        params={
            "writes": {"linear_velocity": BodySelector("robot").write.linear_velocity},
            "noise": torch.tensor((0.5, 0.5, 0.2), dtype=torch.float32),
        },
    )
    body_rot_vel: FuncEventCfg = FuncEventCfg(
        func=reset_body_rot_vel,
        mode="reset",
        params={
            "writes": {"angular_velocity": BodySelector("robot").write.angular_velocity},
            "noise": torch.tensor((0.52, 0.52, 0.78), dtype=torch.float32),
        },
    )
    body_dof_pos: FuncEventCfg


def make_wbt_events_cfg(robot: RobotCfg) -> EventsCfg:
    """Assemble reset routes in the joint-column order used to load WBT clips."""
    joints = JointSelector(entity="robot", names=tuple(robot.key_pose.joint_names), preserve_order=True)
    return EventsCfg(
        body_dof_pos=FuncEventCfg(
            func=reset_body_dof_pos,
            mode="reset",
            params={
                "writes": {"position": joints.write.position, "velocity": joints.write.velocity},
                "noise": 0.1,
                "position_limits": JointPositionLimitsQuery(selection=joints),
            },
        )
    )


@configclass
class WbtEnvCfg(ManagerBasedEnvCfg):
    """Standalone manager-based configuration for whole-body tracking."""

    max_episode_seconds: float = 10.0
    events: EventsCfg = field(kw_only=True)
    sim: SimCfg = SimCfg(dt=0.005)
    ctrl_dt: float = 0.02
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = field(kw_only=True)
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        robot = self.scene.objs.robot
        joint_names = tuple(robot.resolve_name(name) for name in robot.key_pose.joint_names)
        self.commands.motion.joint_names = joint_names
        if "default" not in robot.key_pose.poses:
            raise ValueError("WBT robot must define key pose 'default'")

    def _set_tracked_body_names(self, body_names: tuple[str, ...]) -> None:
        self.commands.motion.tracked_body_names = body_names

    def for_play(self) -> WbtEnvCfg:
        cfg = deepcopy(self)
        cfg.max_episode_seconds = None
        cfg.commands.motion.sampling_mode = "uniform"
        cfg.commands.motion.start_at_timestep_zero_prob = 1.0
        cfg.commands.motion.sequential_clips = True
        cfg.commands.motion.hold_at_clip_end = False
        cfg.events.body_pos.params["noise"] = torch.zeros(3, dtype=torch.float32)
        cfg.events.body_rot.params["noise"] = torch.zeros(3, dtype=torch.float32)
        cfg.events.body_lin_vel.params["noise"] = torch.zeros(3, dtype=torch.float32)
        cfg.events.body_rot_vel.params["noise"] = torch.zeros(3, dtype=torch.float32)
        cfg.events.body_dof_pos.params["noise"] = 0.0
        return cfg
