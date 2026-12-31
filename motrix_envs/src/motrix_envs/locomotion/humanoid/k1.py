# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Booster K1 humanoid velocity-tracking presets and registration."""

from dataclasses import replace
from xml.etree import ElementTree as ET

from motrix_robots.booster import (
    K1_22DOF_MJCF,
    BoosterK1,
)

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import HFieldTerrainCfg
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.humanoid import cfg as humanoid_cfg
from motrix_envs.locomotion.humanoid.cfg import (
    HumanoidVelocityTrackingManagerEnvCfg,
    make_humanoid_walk_cfg,
    make_walk_events_cfg,
)


def _make_k1_robot() -> BoosterK1:
    return BoosterK1(translation=(0.0, 0.0, -0.46))


def _k1_termination_geoms(robot: BoosterK1) -> tuple[str, ...]:
    """Collect all k1_collision_* geom names except those on the foot links."""
    foot_links = (robot.left_foot_link_name, robot.right_foot_link_name)
    trunk = ET.parse(K1_22DOF_MJCF).find("./worldbody/body[@name='trunk']")
    return tuple(
        geom.attrib["name"]
        for link in trunk.iter("body")
        if link.attrib["name"] not in foot_links
        for geom in link.findall("geom")
        if geom.get("name", "").startswith("k1_collision_")
    )


@registry.envcfg("k1-walk-flat")
def make_k1_walk_flat_cfg() -> HumanoidVelocityTrackingManagerEnvCfg:
    """Track walking commands with Booster K1 on flat ground.

    zh_CN: 控制 Booster K1 在平地上跟踪行走指令。
    """
    robot = _make_k1_robot()
    cfg = make_humanoid_walk_cfg(
        robot,
        scene=humanoid_cfg.HumanoidWalkSceneCfg(objs=StandardSceneObjsCfg(robot=robot)),
        termination_geoms=_k1_termination_geoms(robot),
        sole_sites=("left_foot", "right_foot"),
        pose_weights={
            "aahead_yaw_joint": 50.0,
            "aahead_pitch_joint": 50.0,
            "aaleft_shoulder_pitch_joint": 50.0,
            "left_shoulder_roll_joint": 50.0,
            "left_elbow_pitch_joint": 50.0,
            "left_elbow_yaw_joint": 50.0,
            "aaright_shoulder_pitch_joint": 50.0,
            "right_shoulder_roll_joint": 50.0,
            "right_elbow_pitch_joint": 50.0,
            "right_elbow_yaw_joint": 50.0,
            "left_hip_pitch_joint": 0.01,
            "left_hip_roll_joint": 1.0,
            "left_hip_yaw_joint": 5.0,
            "left_knee_pitch_joint": 0.01,
            "left_ankle_pitch_joint": 5.0,
            "left_ankle_roll_joint": 5.0,
            "right_hip_pitch_joint": 0.01,
            "right_hip_roll_joint": 1.0,
            "right_hip_yaw_joint": 5.0,
            "right_knee_pitch_joint": 0.01,
            "right_ankle_pitch_joint": 5.0,
            "right_ankle_roll_joint": 5.0,
        },
    )
    cfg.sim = SimCfg(dt=0.005, solver_iterations=6, solver_tolerance=0.0001)
    cfg.rewards["tracking_lin_vel"].weight = 2.0
    cfg.rewards["tracking_ang_vel"].weight = 1.5
    cfg.rewards["penalty_action_rate"].weight = -2.0
    return cfg


@registry.envcfg("k1-walk-rough")
def make_k1_walk_rough_cfg() -> HumanoidVelocityTrackingManagerEnvCfg:
    """Track walking commands with Booster K1 over uneven terrain.

    zh_CN: 控制 Booster K1 在起伏地形上跟踪行走指令。
    """
    return replace(
        make_k1_walk_flat_cfg(),
        scene=humanoid_cfg.HumanoidWalkSceneCfg(
            assets=humanoid_cfg.TerrainSceneAssetsCfg(),
            objs=StandardSceneObjsCfg(
                floor=HFieldTerrainCfg(
                    hfield="terrain",
                    material="mat_ground",
                ),
                robot=_make_k1_robot(),
            ),
        ),
        events=make_walk_events_cfg(_make_k1_robot(), spawn_xy_range=4.0),
        render_spacing=0.0,
    )


registry.env("k1-walk-flat")(ManagerBasedRLEnv)
registry.env("k1-walk-rough")(ManagerBasedRLEnv)
