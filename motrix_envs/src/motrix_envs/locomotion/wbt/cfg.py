# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Complete, explicit manager configuration factories for whole-body tracking."""

from __future__ import annotations

from copy import deepcopy

import torch

from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import RobotCfg
from motrix_env_core.manager import ManagerObservationGroupCfg
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.observations import FuncObservationCfg, UniformNoiseCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.mdp.observations import (
    actions_obs,
    body_angular_velocity_obs,
    body_joint_vel_obs,
    body_linear_velocity_obs,
)
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.rewards import FuncRewardCfg
from motrix_env_core.rl.manager.terminations import FuncTerminationCfg, time_out
from motrix_env_core.rl.mdp.rewards import action_rate_reward, dof_limit_reward, undesired_contacts_reward
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector
from motrix_envs.config.scene import StandardSceneCfg, StandardSceneObjsCfg
from motrix_envs.locomotion.wbt.mdp.command import WbtMotionCommandCfg
from motrix_envs.locomotion.wbt.mdp.observations import (
    make_dof_pos_rel_obs_cfg,
    motion_joint_obs,
    motion_reference_orientation_obs,
    motion_reference_position_obs,
    robot_body_orientation_obs,
    robot_body_position_in_reference_frame_obs,
)
from motrix_envs.locomotion.wbt.mdp.reset import (
    reset_body_dof_pos,
    reset_body_lin_vel,
    reset_body_pos,
    reset_body_rot,
    reset_body_rot_vel,
)
from motrix_envs.locomotion.wbt.mdp.rewards import (
    global_body_angular_velocity_reward,
    global_body_linear_velocity_reward,
    global_ref_orientation_reward,
    global_ref_position_reward,
    relative_body_orientation_reward,
    relative_body_position_reward,
)
from motrix_envs.locomotion.wbt.mdp.terminations import (
    bad_body_z_termination,
    bad_ref_orientation_termination,
    bad_ref_z_termination,
)


def make_wbt_observations_cfg(
    robot: RobotCfg, tracked_body_names: tuple[str, ...]
) -> dict[str, ManagerObservationGroupCfg]:
    """Bind all observations in the key-pose and tracked-body orders."""
    tracked = LinkSelector(entity="robot", names=tracked_body_names)
    root = RootLinkSelector("robot")
    joints = JointSelector(entity="robot", names=tuple(robot.key_pose.joint_names))
    return {
        "policy": ManagerObservationGroupCfg(
            enable_corruption=True,
            terms={
                "motion_joint": FuncObservationCfg(func=motion_joint_obs),
                "motion_ref_ori_b": FuncObservationCfg(
                    func=motion_reference_orientation_obs,
                    params={"tracked_body_quat": tracked.quaternion},
                    noise=UniformNoiseCfg(amplitude=0.05),
                ),
                "base_ang_vel": FuncObservationCfg(
                    func=body_angular_velocity_obs,
                    params={"base_quat": root.quaternion, "angular_velocity": root.angular_velocity},
                    noise=UniformNoiseCfg(amplitude=0.2),
                ),
                "dof_pos": make_dof_pos_rel_obs_cfg(robot, noise=UniformNoiseCfg(amplitude=0.01)),
                "dof_vel": FuncObservationCfg(
                    func=body_joint_vel_obs,
                    params={"dof_vel": joints.velocity},
                    noise=UniformNoiseCfg(amplitude=0.5),
                ),
                "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
            },
        ),
        "value": ManagerObservationGroupCfg(
            terms={
                "motion_joint": FuncObservationCfg(func=motion_joint_obs),
                "motion_ref_pos_b": FuncObservationCfg(
                    func=motion_reference_position_obs,
                    params={"tracked_body_pos": tracked.position, "tracked_body_quat": tracked.quaternion},
                ),
                "motion_ref_ori_b": FuncObservationCfg(
                    func=motion_reference_orientation_obs, params={"tracked_body_quat": tracked.quaternion}
                ),
                "robot_body_pos_b": FuncObservationCfg(
                    func=robot_body_position_in_reference_frame_obs,
                    params={"tracked_body_pos": tracked.position, "tracked_body_quat": tracked.quaternion},
                ),
                "robot_body_ori_b": FuncObservationCfg(
                    func=robot_body_orientation_obs, params={"tracked_body_quat": tracked.quaternion}
                ),
                "base_lin_vel": FuncObservationCfg(
                    func=body_linear_velocity_obs,
                    params={"base_quat": root.quaternion, "linear_velocity": root.linear_velocity},
                ),
                "base_ang_vel": FuncObservationCfg(
                    func=body_angular_velocity_obs,
                    params={"base_quat": root.quaternion, "angular_velocity": root.angular_velocity},
                ),
                "dof_pos": make_dof_pos_rel_obs_cfg(robot),
                "dof_vel": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": joints.velocity}),
                "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
            },
        ),
    }


def make_wbt_rewards_cfg(
    tracked_body_names: tuple[str, ...], *, exclude_contact_links: tuple[str, ...] = ()
) -> dict[str, FuncRewardCfg]:
    """Declare tracking inputs once and preserve the WBT reward recipe."""
    tracked = LinkSelector(entity="robot", names=tracked_body_names)
    joints = JointSelector(entity="robot")
    return {
        "motion_global_ref_position_error_exp": FuncRewardCfg(
            func=global_ref_position_reward,
            params={"sigma": 0.3, "tracked_body_pos": tracked.position},
            weight=1.0,
        ),
        "motion_global_ref_orientation_error_exp": FuncRewardCfg(
            func=global_ref_orientation_reward,
            params={"sigma": 0.4, "tracked_body_quat": tracked.quaternion},
            weight=0.5,
        ),
        "motion_relative_body_position_error_exp": FuncRewardCfg(
            func=relative_body_position_reward,
            params={"sigma": 0.3, "tracked_body_pos": tracked.position},
            weight=2.0,
        ),
        "motion_relative_body_orientation_error_exp": FuncRewardCfg(
            func=relative_body_orientation_reward,
            params={"sigma": 0.4, "tracked_body_quat": tracked.quaternion},
            weight=1.0,
        ),
        "motion_global_body_lin_vel": FuncRewardCfg(
            func=global_body_linear_velocity_reward,
            params={"sigma": 1.0, "tracked_body_linear_velocity": tracked.linear_velocity},
            weight=1.0,
        ),
        "motion_global_body_ang_vel": FuncRewardCfg(
            func=global_body_angular_velocity_reward,
            params={"sigma": 3.14, "tracked_body_angular_velocity": tracked.angular_velocity},
            weight=1.0,
        ),
        "action_rate_l2": FuncRewardCfg(func=action_rate_reward, params={"action_name": "joint_position"}, weight=-1.0),
        # Cap the existing raw penalty: unstable joints can exceed hard limits in Motrix NP.
        "limits_dof_pos": FuncRewardCfg(
            func=dof_limit_reward,
            params={
                "soft_limit": 0.9,
                "cap": 5.0,
                "position_limits": joints.default_position_limits,
                "robot_dof_pos": joints.position,
            },
            weight=-10.0,
        ),
        "undesired_contacts": FuncRewardCfg(
            func=undesired_contacts_reward,
            params={
                "threshold": 1.0,
                "undesired_contact_forces": LinkSelector(
                    entity="robot", exclude=exclude_contact_links
                ).net_contact_force,
            },
            weight=-0.1,
        ),
    }


def make_wbt_terminations_cfg(
    tracked_body_names: tuple[str, ...], *, body_names: tuple[str, ...] = ()
) -> dict[str, FuncTerminationCfg]:
    """Bind termination subsets and their manager-allocated diagnostics."""
    tracked = LinkSelector(entity="robot", names=tracked_body_names)
    return {
        "time_out": FuncTerminationCfg(func=time_out, time_out=True),
        "bad_ref_z": FuncTerminationCfg(
            func=bad_ref_z_termination,
            params={"threshold": 0.5, "tracked_body_pos": tracked.position},
            metric_names=("ref_z_abs_err",),
        ),
        "bad_ref_ori": FuncTerminationCfg(
            func=bad_ref_orientation_termination,
            params={"threshold": 0.8, "tracked_body_quat": tracked.quaternion},
            metric_names=("ref_ori_abs_err",),
        ),
        "bad_body_z": FuncTerminationCfg(
            func=bad_body_z_termination,
            params={
                "body_indices": tuple(tracked_body_names.index(name) for name in body_names),
                "threshold": 0.25,
                "tracked_body_pos": tracked.position,
            },
            metric_names=("body_z_max_err",),
        ),
    }


def make_wbt_events_cfg(robot: RobotCfg) -> dict[str, FuncEventCfg]:
    """Assemble reset routes in the original execution and clip-joint order."""
    body = BodySelector("robot")
    joints = JointSelector(entity="robot", names=tuple(robot.key_pose.joint_names), preserve_order=True)
    return {
        "body_pos": FuncEventCfg(
            func=reset_body_pos,
            mode="sim_reset",
            params={
                "writes": {"position": body.write.position},
                "noise": torch.tensor((0.05, 0.05, 0.01), dtype=torch.float32),
            },
        ),
        "body_rot": FuncEventCfg(
            func=reset_body_rot,
            mode="sim_reset",
            params={
                "writes": {"rotation": body.write.quaternion},
                "noise": torch.tensor((0.1, 0.1, 0.2), dtype=torch.float32),
            },
        ),
        "body_lin_vel": FuncEventCfg(
            func=reset_body_lin_vel,
            mode="sim_reset",
            params={
                "writes": {"linear_velocity": body.write.linear_velocity},
                "noise": torch.tensor((0.5, 0.5, 0.2), dtype=torch.float32),
            },
        ),
        "body_rot_vel": FuncEventCfg(
            func=reset_body_rot_vel,
            mode="sim_reset",
            params={
                "writes": {"angular_velocity": body.write.angular_velocity},
                "noise": torch.tensor((0.52, 0.52, 0.78), dtype=torch.float32),
            },
        ),
        "body_dof_pos": FuncEventCfg(
            func=reset_body_dof_pos,
            mode="sim_reset",
            params={
                "writes": {"position": joints.write.position, "velocity": joints.write.velocity},
                "noise": 0.1,
                "position_limits": joints.default_position_limits,
            },
        ),
    }


@configclass
class WbtEnvCfg(ManagerBasedRLEnvCfg):
    """WBT playback behavior; task dependencies are assembled by factories."""

    max_episode_seconds: float = 10.0
    sim: SimCfg = SimCfg(dt=0.005)
    ctrl_dt: float = 0.02

    def for_play(self) -> WbtEnvCfg:
        cfg = deepcopy(self)
        cfg.max_episode_seconds = None
        cfg.terminations.pop("time_out", None)
        motion = cfg.commands["motion"]
        motion.sampling_mode = "uniform"
        motion.start_at_timestep_zero_prob = 1.0
        motion.sequential_clips = True
        motion.hold_at_clip_end = False
        cfg.events["body_pos"].params["noise"] = torch.zeros(3, dtype=torch.float32)
        cfg.events["body_rot"].params["noise"] = torch.zeros(3, dtype=torch.float32)
        cfg.events["body_lin_vel"].params["noise"] = torch.zeros(3, dtype=torch.float32)
        cfg.events["body_rot_vel"].params["noise"] = torch.zeros(3, dtype=torch.float32)
        cfg.events["body_dof_pos"].params["noise"] = 0.0
        return cfg


def make_wbt_env_cfg(
    robot: RobotCfg,
    *,
    tracked_body_names: tuple[str, ...],
    reference_body_name: str,
    motion_files: tuple[str, ...] = (),
    bad_body_names: tuple[str, ...] = (),
    exclude_contact_links: tuple[str, ...] = (),
) -> WbtEnvCfg:
    """Build a complete WBT task, with no post-construction dependency wiring."""
    return WbtEnvCfg(
        scene=StandardSceneCfg(objs=StandardSceneObjsCfg(robot=robot)),
        commands={
            "motion": WbtMotionCommandCfg(
                joint_names=tuple(robot.resolve_name(name) for name in robot.key_pose.joint_names),
                tracked_body_names=tracked_body_names,
                reference_body_name=reference_body_name,
                motion_files=motion_files,
            )
        },
        actions={"joint_position": JointPositionActionCfg(action_scales_by_effort_limit_over_p_gain=True)},
        observations=make_wbt_observations_cfg(robot, tracked_body_names),
        rewards=make_wbt_rewards_cfg(tracked_body_names, exclude_contact_links=exclude_contact_links),
        terminations=make_wbt_terminations_cfg(tracked_body_names, body_names=bad_body_names),
        events=make_wbt_events_cfg(robot),
    )
