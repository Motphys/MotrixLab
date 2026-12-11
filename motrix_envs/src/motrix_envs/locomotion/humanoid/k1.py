# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Booster K1 humanoid velocity-tracking presets and registration."""

from dataclasses import replace

from motrix_robots.booster import BoosterK1

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import HFieldTerrainCfg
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
    WalkRewardsCfg,
    make_walk_events_cfg,
    make_walk_terminations_cfg,
)
from motrix_envs.locomotion.humanoid.walk_manager_mdp.rewards import (
    PenaltyCloseFeetXyRewardCfg,
    feet_phase_reward,
    make_pose_reward_cfg,
    penalty_action_rate_reward,
)


def _make_k1_robot() -> BoosterK1:
    return BoosterK1(translation=(0.0, 0.0, -0.46))


# Pinned K1 termination collision inventory, owned by the K1 walk task.
_K1_TERMINATION_GEOMS = (
    "trunk_upper_collision",
    "trunk_lower_collision",
    "head_yaw_collision",
    "head_pitch_collision",
    "left_shoulder_collision",
    "left_elbow_collision",
    "left_hand_collision",
    "right_shoulder_collision",
    "right_elbow_collision",
    "right_hand_collision",
    "left_hip_roll_collision",
    "left_hip_yaw_collision",
    "left_shank_upper_collision",
    "left_shank_lower_collision",
    "right_hip_roll_collision",
    "right_hip_yaw_collision",
    "right_shank_upper_collision",
    "right_shank_lower_collision",
)


def _make_k1_rewards() -> WalkRewardsCfg:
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
                "sole_l": SitePositionQuery(selection=SiteSelector(entity=None, names=("left_foot",))),
                "sole_r": SitePositionQuery(selection=SiteSelector(entity=None, names=("right_foot",))),
            },
            weight=5.0,
        ),
        penalty_close_feet_xy=PenaltyCloseFeetXyRewardCfg(close_feet_threshold=0.15, weight=-10.0),
        pose=make_pose_reward_cfg(
            pose_weights={
                "AAHead_yaw": 50.0,
                "Head_pitch": 50.0,
                "ALeft_Shoulder_Pitch": 50.0,
                "Left_Shoulder_Roll": 50.0,
                "Left_Elbow_Pitch": 50.0,
                "Left_Elbow_Yaw": 50.0,
                "ARight_Shoulder_Pitch": 50.0,
                "Right_Shoulder_Roll": 50.0,
                "Right_Elbow_Pitch": 50.0,
                "Right_Elbow_Yaw": 50.0,
                "Left_Hip_Pitch": 0.01,
                "Left_Hip_Roll": 1.0,
                "Left_Hip_Yaw": 5.0,
                "Left_Knee_Pitch": 0.01,
                "Left_Ankle_Pitch": 5.0,
                "Left_Ankle_Roll": 5.0,
                "Right_Hip_Pitch": 0.01,
                "Right_Hip_Roll": 1.0,
                "Right_Hip_Yaw": 5.0,
                "Right_Knee_Pitch": 0.01,
                "Right_Ankle_Pitch": 5.0,
                "Right_Ankle_Roll": 5.0,
            },
            weight=-0.5,
        ),
    )


@registry.envcfg("k1-walk-flat")
def make_k1_walk_flat_cfg() -> HumanoidVelocityTrackingManagerEnvCfg:
    """Track walking commands with Booster K1 on flat ground.

    zh_CN: 控制 Booster K1 在平地上跟踪行走指令。
    """
    return HumanoidVelocityTrackingManagerEnvCfg(
        scene=humanoid_cfg.HumanoidWalkSceneCfg(
            objs=StandardSceneObjsCfg(robot=_make_k1_robot()),
        ),
        rewards=_make_k1_rewards(),
        terminations=make_walk_terminations_cfg(_K1_TERMINATION_GEOMS),
        sim=SimCfg(dt=0.005, solver_iterations=6, solver_tolerance=1e-4),
    )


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


registry.env("k1-walk-flat")(ManagerEnv)
registry.env("k1-walk-rough")(ManagerEnv)
