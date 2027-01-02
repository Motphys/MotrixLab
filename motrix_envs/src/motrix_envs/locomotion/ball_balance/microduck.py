# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Pollen Robotics Microduck ball-balance preset and registration."""

from pathlib import Path

import torch
from motrix_robots.humanoid import HumanoidRobotCfg
from motrix_robots.microduck import Microduck
from omegaconf import MISSING

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import BodyCfg, MjcfFileCfg, SystemCameraCfg
from motrix_env_core.manager import ManagerObservationGroupCfg
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.observations import FuncObservationCfg, UniformNoiseCfg
from motrix_env_core.mdp.action import (
    JointPositionActionCfg,
)
from motrix_env_core.mdp.observations import (
    actions_obs,
    body_angular_velocity_obs,
    body_joint_vel_obs,
    body_linear_velocity_obs,
    body_projected_gravity_obs,
    link_linear_vel_obs,
    link_position_obs,
)
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.rewards import FuncRewardCfg
from motrix_env_core.rl.manager.terminations import FuncTerminationCfg, time_out
from motrix_env_core.rl.mdp.rewards import action_rate_reward, alive_reward, dof_limit_reward, undesired_contacts_reward
from motrix_env_core.sim.input import JointValuesBinding
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_envs.config.scene import StandardSceneCfg, StandardSceneObjsCfg
from motrix_envs.locomotion.ball_balance.mdp.observations import (
    ball_relative_position_obs,
)
from motrix_envs.locomotion.ball_balance.mdp.reset import (
    _reset_ball,
    reset_body_dof_pos,
    reset_body_lin_vel,
    reset_body_pos,
    reset_body_rot,
    reset_body_rot_vel,
)
from motrix_envs.locomotion.ball_balance.mdp.rewards import (
    ball_under_feet_reward,
    base_height_reward,
    dof_default_reward,
    upright_reward,
)
from motrix_envs.locomotion.ball_balance.mdp.terminations import (
    bad_base_z_termination,
    bad_orientation_termination,
    ball_escaped_termination,
)
from motrix_envs.locomotion.wbt.mdp.observations import (
    make_dof_pos_rel_obs_cfg,
)

_BALL_ASSET_DIR = Path(__file__).parent / "assets"
_BALL_RADIUS = 0.14
# Trunk rests at z=0.12 in the default stand pose; on top of the ball the
# feet stand at the ball apex (2 * radius), lifting the trunk accordingly.
_ROBOT_BASE_SPAWN_Z = 0.12 + 2.0 * _BALL_RADIUS


@configclass(kw_only=True)
class Basketball(BodyCfg):
    """Free sphere prop the robot balances on."""

    model: MjcfFileCfg = MjcfFileCfg(file=_BALL_ASSET_DIR / "basketball.xml")
    base_link_name: str = "basketball"


@configclass
class BallBalanceSceneObjsCfg(StandardSceneObjsCfg):
    """Standard robot scene plus the balance ball prop."""

    ball: BodyCfg = MISSING


@configclass(kw_only=True)
class MicroduckBallBalanceEnvCfg(ManagerBasedRLEnvCfg):
    """Manager-based configuration for Microduck balancing on a basketball."""

    max_episode_seconds: float = 20.0
    sim: SimCfg = SimCfg(dt=0.005, solver_iterations=6, solver_tolerance=1e-4)
    ctrl_dt: float = 0.02
    scene: StandardSceneCfg


def make_ball_balance_cfg(robot: HumanoidRobotCfg) -> MicroduckBallBalanceEnvCfg:
    """Assemble complete groups using the robot's declared joint and foot semantics."""
    joints = JointSelector(entity="robot", names=tuple(robot.key_pose.joint_names))
    limit_joints = JointSelector(entity="robot")
    feet = LinkSelector(entity="robot", names=(robot.left_foot_link_name, robot.right_foot_link_name))
    body = BodySelector("robot")
    ball_body = BodySelector("ball")
    root = body.root
    ball = ball_body.root
    reference = JointValuesBinding(
        selection=joints,
        values=dict(zip(robot.key_pose.joint_names, robot.key_pose.poses["default"], strict=True)),
    )
    return MicroduckBallBalanceEnvCfg(
        scene=StandardSceneCfg(
            system_camera=SystemCameraCfg(lookat=(1.5, 0.9, 0.2), distance=5.0, elevation=-35.0, azimuth=180.0),
            objs=BallBalanceSceneObjsCfg(robot=robot, ball=Basketball()),
        ),
        actions={
            "joint_position": JointPositionActionCfg(
                action_scale=0.5,
                action_scales_by_effort_limit_over_p_gain=False,
            )
        },
        observations={
            "policy": ManagerObservationGroupCfg(
                enable_corruption=True,
                terms={
                    "projected_gravity": FuncObservationCfg(
                        func=body_projected_gravity_obs,
                        params={"base_quat": root.quaternion},
                        noise=UniformNoiseCfg(amplitude=0.05),
                    ),
                    "base_ang_vel": FuncObservationCfg(
                        func=body_angular_velocity_obs,
                        params={
                            "base_quat": root.quaternion,
                            "angular_velocity": root.angular_velocity,
                        },
                        noise=UniformNoiseCfg(amplitude=0.1),
                    ),
                    "ball_pos_b": FuncObservationCfg(
                        func=ball_relative_position_obs,
                        params={
                            "ball_pos": ball.position,
                            "robot_base_pos": root.position,
                            "robot_base_quat": root.quaternion,
                        },
                        noise=UniformNoiseCfg(amplitude=0.02),
                    ),
                    "ball_vel_b": FuncObservationCfg(
                        func=body_linear_velocity_obs,
                        params={
                            "base_quat": root.quaternion,
                            "linear_velocity": ball.linear_velocity,
                        },
                        noise=UniformNoiseCfg(amplitude=0.1),
                    ),
                    "dof_pos": make_dof_pos_rel_obs_cfg(robot, noise=UniformNoiseCfg(amplitude=0.01)),
                    "dof_vel": FuncObservationCfg(
                        func=body_joint_vel_obs,
                        params={"dof_vel": joints.velocity},
                        noise=UniformNoiseCfg(amplitude=0.25),
                    ),
                    "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
                },
            ),
            "value": ManagerObservationGroupCfg(
                terms={
                    "projected_gravity": FuncObservationCfg(
                        func=body_projected_gravity_obs, params={"base_quat": root.quaternion}
                    ),
                    "base_lin_vel": FuncObservationCfg(
                        func=body_linear_velocity_obs,
                        params={
                            "base_quat": root.quaternion,
                            "linear_velocity": root.linear_velocity,
                        },
                    ),
                    "base_ang_vel": FuncObservationCfg(
                        func=body_angular_velocity_obs,
                        params={
                            "base_quat": root.quaternion,
                            "angular_velocity": root.angular_velocity,
                        },
                    ),
                    "ball_pos_b": FuncObservationCfg(
                        func=ball_relative_position_obs,
                        params={
                            "ball_pos": ball.position,
                            "robot_base_pos": root.position,
                            "robot_base_quat": root.quaternion,
                        },
                    ),
                    "ball_vel_b": FuncObservationCfg(
                        func=body_linear_velocity_obs,
                        params={
                            "base_quat": root.quaternion,
                            "linear_velocity": ball.linear_velocity,
                        },
                    ),
                    "ball_pos": FuncObservationCfg(func=link_position_obs, params={"position": ball.position}),
                    "ball_vel": FuncObservationCfg(
                        func=link_linear_vel_obs,
                        params={"linear_velocity": ball.linear_velocity},
                    ),
                    "dof_pos": make_dof_pos_rel_obs_cfg(robot),
                    "dof_vel": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": joints.velocity}),
                    "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
                },
            ),
        },
        rewards={
            "alive": FuncRewardCfg(func=alive_reward, weight=1.0),
            "upright": FuncRewardCfg(
                func=upright_reward,
                params={"base_quat": root.quaternion, "sigma": 0.2},
                weight=4.0,
            ),
            "base_height": FuncRewardCfg(
                func=base_height_reward,
                params={"robot_base_pos": root.position, "target_z": _ROBOT_BASE_SPAWN_Z, "sigma": 0.05},
                weight=1.5,
            ),
            "ball_under_feet": FuncRewardCfg(
                func=ball_under_feet_reward,
                params={"feet_pos": feet.position, "ball_pos": ball.position, "sigma": 0.05},
                weight=3.0,
            ),
            "dof_default": FuncRewardCfg(
                func=dof_default_reward,
                params={"robot_dof_pos": joints.position, "reference": reference, "sigma": 0.5},
                weight=0.5,
            ),
            "action_rate_l2": FuncRewardCfg(
                func=action_rate_reward, params={"action_name": "joint_position"}, weight=-0.5
            ),
            "limits_dof_pos": FuncRewardCfg(
                func=dof_limit_reward,
                params={
                    "soft_limit": 0.9,
                    "cap": 5.0,
                    "position_limits": limit_joints.default_position_limits,
                    "robot_dof_pos": limit_joints.position,
                },
                weight=-5.0,
            ),
            "undesired_contacts": FuncRewardCfg(
                func=undesired_contacts_reward,
                params={
                    "threshold": 0.5,
                    "undesired_contact_forces": LinkSelector(
                        "robot", exclude=(robot.left_foot_link_name, robot.right_foot_link_name)
                    ).net_contact_force,
                },
                weight=-0.2,
            ),
        },
        terminations={
            "time_out": FuncTerminationCfg(func=time_out, time_out=True),
            "bad_base_z": FuncTerminationCfg(
                func=bad_base_z_termination,
                params={"robot_base_pos": root.position, "threshold": 0.22},
                metric_names=("base_z",),
            ),
            "bad_orientation": FuncTerminationCfg(
                func=bad_orientation_termination,
                params={"base_quat": root.quaternion, "threshold": 0.6},
                metric_names=("base_tilt",),
            ),
            "ball_escaped": FuncTerminationCfg(
                func=ball_escaped_termination,
                params={"feet_pos": feet.position, "ball_pos": ball.position, "threshold": 0.20},
                metric_names=("ball_feet_distance",),
            ),
        },
        events={
            "body_pos": FuncEventCfg(
                func=reset_body_pos,
                mode="sim_reset",
                params={
                    "position": body.write.position,
                    "spawn": torch.tensor((0.0, 0.0, _ROBOT_BASE_SPAWN_Z), dtype=torch.float32),
                    "noise_amplitude": torch.tensor((0.02, 0.02, 0.005), dtype=torch.float32),
                    "noise_scale": 1.0,
                },
            ),
            "body_rot": FuncEventCfg(
                func=reset_body_rot,
                mode="sim_reset",
                params={
                    "rotation": body.write.quaternion,
                    "noise_amplitude": torch.tensor((0.05, 0.05, 0.05), dtype=torch.float32),
                    "noise_scale": 1.0,
                },
            ),
            "body_lin_vel": FuncEventCfg(
                func=reset_body_lin_vel,
                mode="sim_reset",
                params={
                    "linear_velocity": body.write.linear_velocity,
                    "noise_amplitude": torch.tensor((0.1, 0.1, 0.05), dtype=torch.float32),
                    "noise_scale": 1.0,
                },
            ),
            "body_rot_vel": FuncEventCfg(
                func=reset_body_rot_vel,
                mode="sim_reset",
                params={
                    "angular_velocity": body.write.angular_velocity,
                    "noise_amplitude": torch.tensor((0.2, 0.2, 0.2), dtype=torch.float32),
                    "noise_scale": 1.0,
                },
            ),
            "body_dof_pos": FuncEventCfg(
                func=reset_body_dof_pos,
                mode="sim_reset",
                params={
                    "writes": {"position": joints.write.position, "velocity": joints.write.velocity},
                    "default_pos": reference,
                    "position_limits": joints.default_position_limits,
                    "noise": 0.05,
                    "noise_scale": 1.0,
                },
            ),
            "ball": FuncEventCfg(
                func=_reset_ball,
                mode="sim_reset",
                params={
                    "position": ball_body.write.position,
                    "linear_velocity": ball_body.write.linear_velocity,
                    "angular_velocity": ball_body.write.angular_velocity,
                    "spawn": torch.tensor((0.0, 0.0, _BALL_RADIUS), dtype=torch.float32),
                    "noise_amplitude": torch.tensor((0.01, 0.01, 0.0), dtype=torch.float32),
                    "velocity_noise_amplitude": torch.tensor((0.05, 0.05, 0.0), dtype=torch.float32),
                    "noise_scale": 1.0,
                },
            ),
        },
    )


@registry.envcfg("microduck-ball-balance")
def make_microduck_ball_balance_cfg() -> MicroduckBallBalanceEnvCfg:
    """Balance on top of a basketball with Microduck.

    zh_CN: 让 Microduck 双脚站在篮球上并保持平衡。
    """
    return make_ball_balance_cfg(Microduck())


registry.env("microduck-ball-balance")(ManagerBasedRLEnv)
