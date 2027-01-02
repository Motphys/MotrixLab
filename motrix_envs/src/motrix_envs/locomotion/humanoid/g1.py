# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Unitree G1 humanoid velocity-tracking presets and registration."""

from dataclasses import replace

import torch
from motrix_robots.unitree import UnitreeG129Dof

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import HFieldTerrainCfg, SystemCameraCfg
from motrix_env_core.config.scene.actuator import RefActuatorCfg
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.mdp.events import root_velocity_kick
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.write import AddBodyLinearVelocityWrite
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.humanoid import cfg as humanoid_cfg
from motrix_envs.locomotion.humanoid.cfg import (
    HumanoidVelocityTrackingManagerEnvCfg,
    make_humanoid_walk_cfg,
    make_walk_events_cfg,
)
from motrix_envs.locomotion.humanoid.mdp.randomization import WalkRandomizationCfg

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


@registry.envcfg("g1-walk-flat")
def make_g129dof_walk_flat_cfg() -> HumanoidVelocityTrackingManagerEnvCfg:
    """Track walking commands with Unitree G1 on flat ground.

    zh_CN: 控制 Unitree G1 在平地上跟踪行走指令。
    """
    robot = UnitreeG129Dof(
        actuators={"all": RefActuatorCfg(delay_min_lag=0, delay_max_lag=1)},
    )
    cfg = make_humanoid_walk_cfg(
        robot,
        scene=humanoid_cfg.HumanoidWalkSceneCfg(
            system_camera=SystemCameraCfg(distance=6.0, elevation=-20.0, azimuth=180.0),
            objs=StandardSceneObjsCfg(robot=robot),
        ),
        termination_geoms=_G1_TERMINATION_GEOMS,
        sole_sites=("left_foot_contact_point", "right_foot_contact_point"),
        pose_weights={name: _G1_POSE_WEIGHTS[name] for name in robot.key_pose.joint_names},
    )
    cfg.sim = SimCfg(dt=0.01, solver_iterations=3, solver_tolerance=0.0001)
    cfg.rewards["tracking_lin_vel"].weight = 2.0
    cfg.rewards["tracking_ang_vel"].weight = 1.5
    cfg.rewards["penalty_action_rate"].weight = -2.0
    cfg.actions["joint_position"] = JointPositionActionCfg(
        action_scale=0.25, action_scales_by_effort_limit_over_p_gain=False
    )
    cfg.commands["walk"].gait_period_randomization_width = 0.2
    # Reset-time dynamics variation accompanies per-episode gait-period jitter;
    # interval pushes add world-frame XY velocity independently.
    cfg.events = make_walk_events_cfg(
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
    )
    cfg.events["push"] = FuncEventCfg(
        func=root_velocity_kick,
        params={
            "max_velocity": torch.tensor((1.0, 1.0, 0.0), dtype=torch.float32),
            "sim_writes": {"velocity": AddBodyLinearVelocityWrite(selection=BodySelector("robot"))},
        },
        mode="interval",
        interval_range_s=(5.0, 10.0),
    )
    return cfg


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
        events={
            **flat.events,
            "humanoid_state": replace(
                flat.events["humanoid_state"], params={**flat.events["humanoid_state"].params, "spawn_xy_range": 4.0}
            ),
        },
        render_spacing=0.0,
    )


registry.env("g1-walk-flat")(ManagerBasedRLEnv)
registry.env("g1-walk-rough")(ManagerBasedRLEnv)
