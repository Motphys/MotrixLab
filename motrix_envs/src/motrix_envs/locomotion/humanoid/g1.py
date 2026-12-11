# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Unitree G1 humanoid velocity-tracking presets and registration."""

from dataclasses import replace

from motrix_robots.unitree import UnitreeG129Dof

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import HFieldTerrainCfg, SystemCameraCfg
from motrix_env_core.config.scene.actuator import RefActuatorCfg
from motrix_env_core.manager import ManagerEnv
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.mdp.events import root_velocity_kick
from motrix_env_core.mdp.rewards import tracking_ang_vel_z_reward, tracking_lin_vel_xy_reward
from motrix_env_core.sim import SitePositionQuery
from motrix_env_core.sim.model import TerrainHeightQuery
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.link import RootLinkSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_env_core.sim.write import AddBodyLinearVelocityWrite
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.humanoid import cfg as humanoid_cfg
from motrix_envs.locomotion.humanoid.cfg import (
    HumanoidVelocityTrackingManagerEnvCfg,
    WalkRewardsCfg,
    make_walk_events_cfg,
    make_walk_terminations_cfg,
)
from motrix_envs.locomotion.humanoid.walk_manager_mdp.command import WalkCommandCfg
from motrix_envs.locomotion.humanoid.walk_manager_mdp.randomization import WalkRandomizationCfg
from motrix_envs.locomotion.humanoid.walk_manager_mdp.rewards import (
    PenaltyCloseFeetXyRewardCfg,
    feet_phase_reward,
    make_pose_reward_cfg,
    penalty_action_rate_reward,
)

# Pinned G1 termination collision inventory, owned by the G1 walk task.
_G1_TERMINATION_GEOMS = (
    "pelvis_collision",
    "left_thigh",
    "right_thigh",
    "torso_collision1",
    "torso_collision2",
    "torso_collision3",
    "head_collision",
    "left_shoulder_yaw_collision",
    "right_shoulder_yaw_collision",
)


# Differentiated pose weights carried over from the direct-env G1 preset:
# the torso and arms are pinned hard (50.0) so the policy cannot lean or yaw
# the upper body to compensate, hip_yaw and ankles are held moderately (5.0),
# and hip_pitch/knee stay nearly free (0.01) for swinging legs.
_G1_POSE_WEIGHTS = {
    **{name: 0.01 for name in ("left_hip_pitch_joint", "right_hip_pitch_joint", "left_knee_joint", "right_knee_joint")},
    **{name: 1.0 for name in ("left_hip_roll_joint", "right_hip_roll_joint")},
    **{
        name: 5.0
        for name in (
            "left_hip_yaw_joint",
            "right_hip_yaw_joint",
            "left_ankle_pitch_joint",
            "right_ankle_pitch_joint",
            "left_ankle_roll_joint",
            "right_ankle_roll_joint",
        )
    },
    **{
        name: 50.0
        for name in (
            "waist_yaw_joint",
            "waist_roll_joint",
            "waist_pitch_joint",
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "left_elbow_joint",
            "left_wrist_roll_joint",
            "left_wrist_pitch_joint",
            "left_wrist_yaw_joint",
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
            "right_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
        )
    },
}


def _make_g1_rewards(robot: UnitreeG129Dof) -> WalkRewardsCfg:
    return WalkRewardsCfg(
        tracking_lin_vel=FuncRewardCfg(
            func=tracking_lin_vel_xy_reward,
            params={
                "sigma": 0.25,
                "base_quat": RootLinkSelector("robot").quaternion,
                "base_lin_vel": RootLinkSelector("robot").linear_velocity,
                "command_name": "walk",
            },
            weight=2.0,
        ),
        tracking_ang_vel=FuncRewardCfg(
            func=tracking_ang_vel_z_reward,
            params={
                "sigma": 0.25,
                "base_quat": RootLinkSelector("robot").quaternion,
                "base_ang_vel": RootLinkSelector("robot").angular_velocity,
                "command_name": "walk",
            },
            weight=1.5,
        ),
        penalty_action_rate=FuncRewardCfg(func=penalty_action_rate_reward, weight=-2.0),
        feet_phase=FuncRewardCfg(
            func=feet_phase_reward,
            params={
                "swing_height": 0.09,
                "feet_phase_sigma": 0.008,
                "heightfield": TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor")),
                "sole_l": SitePositionQuery(selection=SiteSelector(entity=None, names=("left_foot_contact_point",))),
                "sole_r": SitePositionQuery(selection=SiteSelector(entity=None, names=("right_foot_contact_point",))),
            },
            weight=5.0,
        ),
        penalty_close_feet_xy=PenaltyCloseFeetXyRewardCfg(close_feet_threshold=0.15, weight=-10.0),
        pose=make_pose_reward_cfg(
            pose_weights={name: _G1_POSE_WEIGHTS[name] for name in robot.key_pose.joint_names}, weight=-0.5
        ),
    )


@registry.envcfg("g1-walk-flat")
def make_g129dof_walk_flat_cfg() -> HumanoidVelocityTrackingManagerEnvCfg:
    """Track walking commands with Unitree G1 on flat ground.

    zh_CN: 控制 Unitree G1 在平地上跟踪行走指令。
    """
    robot = UnitreeG129Dof(
        actuators={"all": RefActuatorCfg(delay_min_lag=0, delay_max_lag=1)},
    )
    return HumanoidVelocityTrackingManagerEnvCfg(
        scene=humanoid_cfg.HumanoidWalkSceneCfg(
            system_camera=SystemCameraCfg(distance=6.0, elevation=-20.0, azimuth=180.0),
            objs=StandardSceneObjsCfg(robot=robot),
        ),
        rewards=_make_g1_rewards(robot),
        terminations=make_walk_terminations_cfg(_G1_TERMINATION_GEOMS),
        # Holosoma g1_29dof_randomization parity: reset-time kp/kd, friction,
        # mass, and base-com randomization plus per-episode gait-period jitter.
        # Interval pushes add world XY velocity.
        actions=humanoid_cfg.WalkActionsCfg(
            joint_position=JointPositionActionCfg(
                action_scale=0.25,
                action_scales_by_effort_limit_over_p_gain=False,
            )
        ),
        commands=humanoid_cfg.WalkCommandsCfg(walk=WalkCommandCfg(gait_period_randomization_width=0.2)),
        events=replace(
            make_walk_events_cfg(
                robot,
                randomization=WalkRandomizationCfg(
                    enabled=True,
                    kp_scale_range=(0.9, 1.1),
                    damping_scale_range=(0.9, 1.1),
                    sliding_friction_range=(0.5, 1.25),
                    link_mass_scale_range=(0.9, 1.2),
                    base_mass_offset_range=(-1.0, 3.0),
                    base_com_offset_noise=(0.05, 0.05, 0.05),
                ),
            ),
            push=FuncEventCfg(
                func=root_velocity_kick,
                params={
                    "max_velocity": (1.0, 1.0, 0.0),
                    "sim_writes": {"velocity": AddBodyLinearVelocityWrite(selection=BodySelector("robot"))},
                },
                mode="interval",
                interval_range_s=(5.0, 10.0),
            ),
        ),
        sim=SimCfg(dt=0.01, solver_iterations=3, solver_tolerance=1e-4),
    )


@registry.envcfg("g1-walk-rough")
def make_g129dof_walk_rough_cfg() -> HumanoidVelocityTrackingManagerEnvCfg:
    """Track walking commands with Unitree G1 over uneven terrain.

    zh_CN: 控制 Unitree G1 在起伏地形上跟踪行走指令。
    """
    flat = make_g129dof_walk_flat_cfg()
    return replace(
        flat,
        scene=humanoid_cfg.HumanoidWalkSceneCfg(
            system_camera=SystemCameraCfg(distance=6.0, elevation=-20.0, azimuth=180.0),
            assets=humanoid_cfg.TerrainSceneAssetsCfg(),
            objs=StandardSceneObjsCfg(
                floor=HFieldTerrainCfg(hfield="terrain", material="mat_ground"),
                robot=flat.scene.objs.robot,
            ),
        ),
        events=replace(make_walk_events_cfg(flat.scene.objs.robot, spawn_xy_range=4.0), push=flat.events.push),
        render_spacing=0.0,
    )


registry.env("g1-walk-flat")(ManagerEnv)
registry.env("g1-walk-rough")(ManagerEnv)
