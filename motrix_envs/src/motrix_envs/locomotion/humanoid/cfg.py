# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared configuration for the manager-based humanoid velocity-tracking task.

Robot presets (``g1`` / ``k1`` / ``microduck`` / ``dex_evt``) provide the
scene and model element names. The factory binds those scene facts to complete
manager groups; presets then change only their explicit task parameters.
Functional terms own numerical observations, rewards, resets and terminations;
the stateful walk command owns gait timing and the penalty-scale curriculum.
Compile-time model queries provide terrain and initial-pose facts. No environment
subclass is needed.
"""

import re

import torch
from motrix_robots.humanoid import HumanoidRobotCfg

from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    NoiseTerrainGeneratorCfg,
    ProceduralHFieldAssetCfg,
    SystemCameraCfg,
)
from motrix_env_core.manager import (
    ManagerBasedEnvCfg,
    ManagerObservationGroupCfg,
)
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.observations import FuncObservationCfg, UniformNoiseCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg, time_out
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.mdp.observations import (
    actions_obs,
    body_angular_velocity_obs,
    body_joint_pos_rel_obs,
    body_joint_vel_obs,
    body_linear_velocity_obs,
    body_projected_gravity_obs,
    command_obs,
)
from motrix_env_core.mdp.randomization import randomize_parameter, randomize_parameter_offset
from motrix_env_core.mdp.rewards import (
    alive_reward,
    tracking_ang_vel_z_reward,
    tracking_lin_vel_xy_reward,
)
from motrix_env_core.mdp.terminations import colliding_termination
from motrix_env_core.sim import (
    BodyJointPositionQuery,
    BodyJointVelocityQuery,
    GeomPairCollidingQuery,
    SitePositionQuery,
)
from motrix_env_core.sim.model import (
    ActuatorDampingQuery,
    ActuatorKpQuery,
    GeomFrictionQuery,
    InitialBodyJointPositionQuery,
    InitialLinkQuaternionQuery,
    LinkCenterOfMassQuery,
    LinkMassQuery,
    TerrainHeightQuery,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_env_core.sim.write import (
    ActuatorDampingWrite,
    ActuatorKpWrite,
    GeomFrictionWrite,
    LinkComWrite,
    LinkMassWrite,
)
from motrix_envs.config.scene import StandardSceneAssetsCfg, StandardSceneCfg
from motrix_envs.locomotion.humanoid.mdp.command import WalkCommandCfg
from motrix_envs.locomotion.humanoid.mdp.observations import gait_phase_obs
from motrix_envs.locomotion.humanoid.mdp.randomization import WalkRandomizationCfg
from motrix_envs.locomotion.humanoid.mdp.reset import (
    randomize_walk_base_mass,
    randomize_walk_friction,
    reset_walk_state,
)
from motrix_envs.locomotion.humanoid.mdp.rewards import (
    feet_phase_reward,
    make_pose_reward_cfg,
    penalty_action_rate_reward,
    penalty_ang_vel_xy_reward,
    penalty_close_feet_xy_reward,
    penalty_feet_ori_reward,
    penalty_orientation_reward,
)


@configclass
class TerrainSceneAssetsCfg(StandardSceneAssetsCfg):
    terrain: ProceduralHFieldAssetCfg = ProceduralHFieldAssetCfg(
        generator=NoiseTerrainGeneratorCfg(
            seed=0,
            height_scale=0.05,
            flip_y=True,
        ),
        size=(32.0, 32.0),
        shape=(320, 320),
    )


@configclass
class HumanoidWalkSceneCfg(StandardSceneCfg):
    """Standard humanoid-walk scene with consistent playback framing."""

    system_camera: SystemCameraCfg = SystemCameraCfg(distance=6.0, elevation=-20.0, azimuth=180.0)


def make_walk_events_cfg(
    robot: HumanoidRobotCfg,
    *,
    ground_geom: str = "floor",
    spawn_xy_range: float = 0.0,
    randomization: WalkRandomizationCfg = WalkRandomizationCfg(),
) -> dict[str, FuncEventCfg]:
    """Assemble state and independently enabled dynamics events from scene cfg facts."""
    base = BodySelector("robot")
    joints = JointSelector("robot")
    events = {
        "humanoid_state": FuncEventCfg(
            func=reset_walk_state,
            mode="reset",
            params={
                "initial_position": base.default_position,
                "initial_quaternion": base.default_quaternion,
                "default_joint_position": joints.default_position,
                "heightfield": TerrainHeightQuery(selection=GeomSelector(entity=None, names=ground_geom)),
                "spawn_xy_range": spawn_xy_range,
                "writes": {
                    "position": base.write.position,
                    "rotation": base.write.quaternion,
                    "linear_velocity": base.write.linear_velocity,
                    "angular_velocity": base.write.angular_velocity,
                    "joints_position": joints.write.position,
                    "joints_velocity": joints.write.velocity,
                },
            },
        )
    }
    if not randomization.enabled:
        return events
    if randomization.kp_scale_range[1] > randomization.kp_scale_range[0]:
        events["randomize_kp"] = FuncEventCfg(
            func=randomize_parameter,
            mode="reset",
            params={
                "nominal": ActuatorKpQuery(selection=ActuatorSelector(entity=None)),
                "ranges": randomization.kp_scale_range,
                "output": ActuatorKpWrite(selection=ActuatorSelector(entity=None)),
            },
        )
    if randomization.damping_scale_range[1] > randomization.damping_scale_range[0]:
        events["randomize_damping"] = FuncEventCfg(
            func=randomize_parameter,
            mode="reset",
            params={
                "nominal": ActuatorDampingQuery(selection=ActuatorSelector(entity=None)),
                "ranges": randomization.damping_scale_range,
                "output": ActuatorDampingWrite(selection=ActuatorSelector(entity=None)),
            },
        )
    if (
        randomization.sliding_friction_range is not None
        and randomization.sliding_friction_range[1] > randomization.sliding_friction_range[0]
    ):
        events["randomize_friction"] = FuncEventCfg(
            func=randomize_walk_friction,
            mode="reset",
            params={
                "nominal": GeomFrictionQuery(selection=GeomSelector(entity=None, names=ground_geom)),
                "scale_range": randomization.sliding_friction_range,
                "output": GeomFrictionWrite(selection=GeomSelector(entity=None, names=(ground_geom,))),
            },
        )
    if randomization.link_mass_scale_range[1] > randomization.link_mass_scale_range[0]:
        nonbase = LinkSelector("robot", patterns=(f"(?!{re.escape(robot.base_link_name)}$).*",))
        events["randomize_link_mass"] = FuncEventCfg(
            func=randomize_parameter,
            mode="reset",
            params={
                "nominal": LinkMassQuery(selection=nonbase),
                "ranges": randomization.link_mass_scale_range,
                "output": LinkMassWrite(selection=nonbase),
            },
        )
    if randomization.base_mass_offset_range[1] > randomization.base_mass_offset_range[0]:
        names = (robot.resolved_base_link_name,)
        events["randomize_base_mass"] = FuncEventCfg(
            func=randomize_walk_base_mass,
            mode="reset",
            params={
                "nominal": LinkMassQuery(selection=LinkSelector(entity=None, names=names)),
                "offset_range": randomization.base_mass_offset_range,
                "output": LinkMassWrite(selection=LinkSelector(entity=None, names=names)),
            },
        )
    if any(width > 0.0 for width in randomization.base_com_offset_noise):
        events["randomize_base_com"] = FuncEventCfg(
            func=randomize_parameter_offset,
            mode="reset",
            params={
                "nominal": LinkCenterOfMassQuery(
                    selection=LinkSelector(entity=None, names=(robot.resolved_base_link_name,))
                ),
                "amplitude": torch.tensor(randomization.base_com_offset_noise),
                "output": LinkComWrite(selection=LinkSelector(entity=None, names=(robot.resolved_base_link_name,))),
            },
        )
    return events


@configclass(kw_only=True)
class HumanoidVelocityTrackingManagerEnvCfg(ManagerBasedEnvCfg):
    """Complete manager configuration assembled by ``make_humanoid_walk_cfg``."""

    scene: HumanoidWalkSceneCfg
    max_episode_seconds: float = 20.0
    sim: SimCfg = SimCfg(dt=0.005)
    ctrl_dt: float = 0.02


def make_humanoid_walk_cfg(
    robot: HumanoidRobotCfg,
    *,
    scene: HumanoidWalkSceneCfg,
    termination_geoms: tuple[str, ...],
    sole_sites: tuple[str, str],
    pose_weights: dict[str, float],
    ground_geom: str = "floor",
    ctrl_dt: float = 0.02,
) -> HumanoidVelocityTrackingManagerEnvCfg:
    """Bind scene facts explicitly and return complete, independently editable groups."""
    body = BodySelector("robot")
    root = body.root
    feet = LinkSelector("robot", names=(robot.left_foot_link_name, robot.right_foot_link_name))
    heightfield = TerrainHeightQuery(selection=GeomSelector(entity=None, names=ground_geom))
    sole_left = SitePositionQuery(selection=SiteSelector(entity=None, names=(sole_sites[0],)))
    sole_right = SitePositionQuery(selection=SiteSelector(entity=None, names=(sole_sites[1],)))
    return HumanoidVelocityTrackingManagerEnvCfg(
        scene=scene,
        ctrl_dt=ctrl_dt,
        actions={"joint_position": JointPositionActionCfg(action_scale=0.5)},
        commands={"walk": WalkCommandCfg(ctrl_dt=ctrl_dt)},
        events=make_walk_events_cfg(robot, ground_geom=ground_geom),
        observations={
            "policy": ManagerObservationGroupCfg(
                enable_corruption=True,
                terms={
                    "base_ang_vel": FuncObservationCfg(
                        func=body_angular_velocity_obs,
                        params={"base_quat": root.quaternion, "angular_velocity": root.angular_velocity},
                        scale=0.25,
                    ),
                    "projected_gravity": FuncObservationCfg(
                        func=body_projected_gravity_obs, params={"base_quat": root.quaternion}
                    ),
                    "command": FuncObservationCfg(func=command_obs, params={"command_name": "walk"}),
                    "joint_pos": FuncObservationCfg(
                        func=body_joint_pos_rel_obs,
                        params={
                            "joint_pos": BodyJointPositionQuery(selection=body),
                            "defaults": InitialBodyJointPositionQuery(selection=body),
                        },
                        scale=1.0,
                        noise=UniformNoiseCfg(amplitude=0.01),
                    ),
                    "joint_vel": FuncObservationCfg(
                        func=body_joint_vel_obs,
                        params={"dof_vel": BodyJointVelocityQuery(selection=body)},
                        scale=0.05,
                        noise=UniformNoiseCfg(amplitude=2.0),
                    ),
                    "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
                    "sin_phase": FuncObservationCfg(func=gait_phase_obs),
                    "cos_phase": FuncObservationCfg(func=gait_phase_obs, params={"offset": 2}),
                },
            ),
            "value": ManagerObservationGroupCfg(
                terms={
                    "base_lin_vel": FuncObservationCfg(
                        func=body_linear_velocity_obs,
                        params={"base_quat": root.quaternion, "linear_velocity": root.linear_velocity},
                        scale=2.0,
                    ),
                    "base_ang_vel": FuncObservationCfg(
                        func=body_angular_velocity_obs,
                        params={"base_quat": root.quaternion, "angular_velocity": root.angular_velocity},
                        scale=0.25,
                    ),
                    "projected_gravity": FuncObservationCfg(
                        func=body_projected_gravity_obs, params={"base_quat": root.quaternion}
                    ),
                    "command": FuncObservationCfg(func=command_obs, params={"command_name": "walk"}),
                    "joint_pos": FuncObservationCfg(
                        func=body_joint_pos_rel_obs,
                        params={
                            "joint_pos": BodyJointPositionQuery(selection=body),
                            "defaults": InitialBodyJointPositionQuery(selection=body),
                        },
                        scale=1.0,
                    ),
                    "joint_vel": FuncObservationCfg(
                        func=body_joint_vel_obs, params={"dof_vel": BodyJointVelocityQuery(selection=body)}, scale=0.05
                    ),
                    "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
                    "sin_phase": FuncObservationCfg(func=gait_phase_obs),
                    "cos_phase": FuncObservationCfg(func=gait_phase_obs, params={"offset": 2}),
                }
            ),
        },
        rewards={
            "tracking_lin_vel": FuncRewardCfg(
                func=tracking_lin_vel_xy_reward,
                params={
                    "sigma": 0.25,
                    "base_quat": root.quaternion,
                    "base_lin_vel": root.linear_velocity,
                    "command_name": "walk",
                },
                weight=4.0,
            ),
            "tracking_ang_vel": FuncRewardCfg(
                func=tracking_ang_vel_z_reward,
                params={
                    "sigma": 0.25,
                    "base_quat": root.quaternion,
                    "base_ang_vel": root.angular_velocity,
                    "command_name": "walk",
                },
                weight=3.0,
            ),
            "penalty_ang_vel_xy": FuncRewardCfg(
                func=penalty_ang_vel_xy_reward,
                params={"base_quat": root.quaternion, "base_ang_vel": root.angular_velocity},
                weight=-1.0,
            ),
            "penalty_orientation": FuncRewardCfg(
                func=penalty_orientation_reward, params={"base_quat": root.quaternion}, weight=-10.0
            ),
            "penalty_action_rate": FuncRewardCfg(func=penalty_action_rate_reward, weight=-0.5),
            "feet_phase": FuncRewardCfg(
                func=feet_phase_reward,
                params={
                    "swing_height": 0.09,
                    "feet_phase_sigma": 0.008,
                    "heightfield": heightfield,
                    "sole_l": sole_left,
                    "sole_r": sole_right,
                },
                weight=5.0,
            ),
            "pose": make_pose_reward_cfg(pose_weights=pose_weights, weight=-0.5),
            "penalty_close_feet_xy": FuncRewardCfg(
                func=penalty_close_feet_xy_reward,
                params={"close_feet_threshold": 0.15, "base_quat": root.quaternion, "foot_pos": feet.position},
                weight=-10.0,
            ),
            "penalty_feet_ori": FuncRewardCfg(
                func=penalty_feet_ori_reward,
                params={
                    "initial_foot_quaternion": InitialLinkQuaternionQuery(selection=feet),
                    "foot_quat": feet.quaternion,
                },
                weight=-5.0,
            ),
            "alive": FuncRewardCfg(func=alive_reward, weight=10.0),
        },
        terminations={
            "time_out": FuncTerminationCfg(func=time_out, time_out=True),
            "colliding": FuncTerminationCfg(
                func=colliding_termination,
                params={
                    "colliding": GeomPairCollidingQuery(
                        selection=GeomPairSelector(pairs=tuple((name, ground_geom) for name in termination_geoms))
                    )
                },
            ),
        },
    )
