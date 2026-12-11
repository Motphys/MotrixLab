# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Pollen Robotics Microduck humanoid velocity-tracking presets and registration."""

from dataclasses import replace

from motrix_robots.microduck import Microduck

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import HFieldTerrainCfg, SystemCameraCfg
from motrix_env_core.manager import ManagerEnv
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.mdp.rewards import tracking_ang_vel_z_reward, tracking_lin_vel_xy_reward
from motrix_env_core.sim import SitePositionQuery
from motrix_env_core.sim.model import TerrainHeightQuery
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.link import RootLinkSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.humanoid import cfg as humanoid_cfg
from motrix_envs.locomotion.humanoid.cfg import (
    HumanoidVelocityTrackingManagerEnvCfg,
    WalkCommandsCfg,
    WalkRewardsCfg,
    make_walk_events_cfg,
    make_walk_terminations_cfg,
)
from motrix_envs.locomotion.humanoid.walk_manager_mdp.command import WalkCommandCfg
from motrix_envs.locomotion.humanoid.walk_manager_mdp.rewards import (
    PenaltyCloseFeetXyRewardCfg,
    feet_phase_reward,
    make_pose_reward_cfg,
    penalty_action_rate_reward,
)


def _make_microduck_robot() -> Microduck:
    return Microduck()


# Pinned Microduck termination collision inventory, owned by the Microduck walk task.
_MICRODUCK_TERMINATION_GEOMS = ("trunk_collision",)


def _make_microduck_rewards() -> WalkRewardsCfg:
    return WalkRewardsCfg(
        tracking_lin_vel=FuncRewardCfg(
            func=tracking_lin_vel_xy_reward,
            params={
                "sigma": 0.15,
                "base_quat": RootLinkSelector("robot").quaternion,
                "base_lin_vel": RootLinkSelector("robot").linear_velocity,
                "command_name": "walk",
            },
            weight=10.0,
        ),
        tracking_ang_vel=FuncRewardCfg(
            func=tracking_ang_vel_z_reward,
            params={
                "sigma": 0.15,
                "base_quat": RootLinkSelector("robot").quaternion,
                "base_ang_vel": RootLinkSelector("robot").angular_velocity,
                "command_name": "walk",
            },
            weight=3.0,
        ),
        penalty_action_rate=FuncRewardCfg(func=penalty_action_rate_reward, weight=-0.5),
        feet_phase=FuncRewardCfg(
            func=feet_phase_reward,
            params={
                "swing_height": 0.04,
                "feet_phase_sigma": 0.002,
                "heightfield": TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor")),
                "sole_l": SitePositionQuery(selection=SiteSelector(entity=None, names=("left_foot",))),
                "sole_r": SitePositionQuery(selection=SiteSelector(entity=None, names=("right_foot",))),
            },
            weight=8.0,
        ),
        penalty_close_feet_xy=PenaltyCloseFeetXyRewardCfg(close_feet_threshold=0.05, weight=-10.0),
        pose=make_pose_reward_cfg(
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
            weight=-0.5,
        ),
    )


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
    return HumanoidVelocityTrackingManagerEnvCfg(
        scene=_make_microduck_scene(),
        commands=WalkCommandsCfg(walk=WalkCommandCfg(gait_period=0.5)),
        rewards=_make_microduck_rewards(),
        terminations=make_walk_terminations_cfg(_MICRODUCK_TERMINATION_GEOMS),
        sim=SimCfg(dt=0.005, solver_iterations=6, solver_tolerance=1e-4),
    )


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


registry.env("microduck-walk-flat")(ManagerEnv)
registry.env("microduck-walk-rough")(ManagerEnv)
