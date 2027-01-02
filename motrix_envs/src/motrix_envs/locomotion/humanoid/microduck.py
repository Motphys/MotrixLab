# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Pollen Robotics Microduck humanoid velocity-tracking presets and registration."""

from dataclasses import replace

from motrix_robots.microduck import Microduck

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import HFieldTerrainCfg, SystemCameraCfg
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.humanoid import cfg as humanoid_cfg
from motrix_envs.locomotion.humanoid.cfg import (
    HumanoidVelocityTrackingManagerEnvCfg,
    make_humanoid_walk_cfg,
    make_walk_events_cfg,
)


def _make_microduck_robot() -> Microduck:
    return Microduck()


# Pinned Microduck termination collision inventory, owned by the Microduck walk task.
_MICRODUCK_TERMINATION_GEOMS = ("trunk_collision",)


def _make_microduck_scene() -> humanoid_cfg.HumanoidWalkSceneCfg:
    # Microduck is a ~25 cm robot; frame the lead env much closer than
    # the full-size humanoid default camera (grid center at z=0.75).
    return humanoid_cfg.HumanoidWalkSceneCfg(
        system_camera=SystemCameraCfg(
            lookat=(0.0, 0.0, 0.12),
            distance=0.35,
            elevation=-20.0,
            azimuth=180.0,
        ),
        objs=StandardSceneObjsCfg(robot=_make_microduck_robot()),
    )


@registry.envcfg("microduck-walk-flat")
def make_microduck_walk_flat_cfg() -> HumanoidVelocityTrackingManagerEnvCfg:
    """Track walking commands with Microduck on flat ground.

    zh_CN: 控制 Microduck 小型双足机器人在平地上跟踪行走指令。
    """
    scene = _make_microduck_scene()
    cfg = make_humanoid_walk_cfg(
        scene.objs.robot,
        scene=scene,
        termination_geoms=_MICRODUCK_TERMINATION_GEOMS,
        sole_sites=("left_foot", "right_foot"),
        pose_weights={
            "left_hip_yaw": 5.0,
            "left_hip_roll": 1.0,
            "left_hip_pitch": 0.01,
            "left_knee": 0.01,
            "left_ankle": 5.0,
            "neck_pitch": 50.0,
            "head_pitch": 50.0,
            "head_yaw": 50.0,
            "head_roll": 50.0,
            "right_hip_yaw": 5.0,
            "right_hip_roll": 1.0,
            "right_hip_pitch": 0.01,
            "right_knee": 0.01,
            "right_ankle": 5.0,
        },
    )
    cfg.sim = SimCfg(dt=0.005, solver_iterations=6, solver_tolerance=0.0001)
    cfg.rewards["tracking_lin_vel"].weight = 10.0
    cfg.rewards["tracking_ang_vel"].weight = 3.0
    cfg.rewards["penalty_action_rate"].weight = -0.5
    cfg.commands["walk"].gait_period = 0.5
    cfg.rewards["tracking_lin_vel"].params["sigma"] = 0.15
    cfg.rewards["tracking_ang_vel"].params["sigma"] = 0.15
    cfg.rewards["feet_phase"].weight = 8.0
    cfg.rewards["feet_phase"].params.update(swing_height=0.04, feet_phase_sigma=0.002)
    cfg.rewards["penalty_close_feet_xy"].params["close_feet_threshold"] = 0.05
    return cfg


@registry.envcfg("microduck-walk-rough")
def make_microduck_walk_rough_cfg() -> HumanoidVelocityTrackingManagerEnvCfg:
    """Track walking commands with Microduck over uneven terrain.

    zh_CN: 控制 Microduck 小型双足机器人在起伏地形上跟踪行走指令。
    """
    flat = make_microduck_walk_flat_cfg()
    return replace(
        flat,
        scene=humanoid_cfg.HumanoidWalkSceneCfg(
            assets=humanoid_cfg.TerrainSceneAssetsCfg(),
            system_camera=flat.scene.system_camera,
            objs=StandardSceneObjsCfg(
                floor=HFieldTerrainCfg(
                    hfield="terrain",
                    material="mat_ground",
                ),
                robot=_make_microduck_robot(),
            ),
        ),
        events=make_walk_events_cfg(_make_microduck_robot(), spawn_xy_range=4.0),
        render_spacing=0.0,
    )


registry.env("microduck-walk-flat")(ManagerBasedRLEnv)
registry.env("microduck-walk-rough")(ManagerBasedRLEnv)
