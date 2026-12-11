# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared G1 whole-body tracking configuration."""

from dataclasses import InitVar
from pathlib import Path

from motrix_robots.unitree import UnitreeG129Dof

from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SystemCameraCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.mdp.rewards import action_rate_reward
from motrix_envs.config.scene import StandardSceneCfg, StandardSceneObjsCfg
from motrix_envs.locomotion.wbt.cfg import (
    CommandsCfg,
    EventsCfg,
    ObservationsCfg,
    RewardsCfg,
    TerminationsCfg,
    WbtEnvCfg,
    make_wbt_events_cfg,
    make_wbt_observations_cfg,
)
from motrix_envs.locomotion.wbt.mdp.command import WbtMotionCommandCfg
from motrix_envs.locomotion.wbt.mdp.terminations import BadBodyZTerminationCfg

MOTION_DIR = Path(__file__).resolve().parent.parent / "assets" / "motion" / "g1"
G1_TRACKED_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


@configclass(kw_only=True)
class G1WbtEnvCfg(WbtEnvCfg):
    """Whole-body tracking configuration specialized for Unitree G1."""

    motion_files: InitVar[tuple[str, ...] | None] = None
    commands: CommandsCfg = CommandsCfg(motion=WbtMotionCommandCfg())
    sim: SimCfg = SimCfg(dt=0.005, solver_iterations=3)
    scene: StandardSceneCfg = StandardSceneCfg(
        system_camera=SystemCameraCfg(distance=6.0, elevation=-20.0, azimuth=180.0),
        objs=StandardSceneObjsCfg(robot=UnitreeG129Dof()),
    )
    events: EventsCfg = make_wbt_events_cfg(scene.objs.robot)
    observations: ObservationsCfg = make_wbt_observations_cfg(scene.objs.robot)
    rewards: RewardsCfg = RewardsCfg(
        action_rate_l2=FuncRewardCfg(func=action_rate_reward, params={"action_name": "joint_position"}, weight=-0.5)
    )
    terminations: TerminationsCfg = TerminationsCfg(
        bad_body_z=BadBodyZTerminationCfg(
            threshold=0.25,
            body_names=(
                "left_ankle_roll_link",
                "right_ankle_roll_link",
                "left_wrist_yaw_link",
                "right_wrist_yaw_link",
            ),
        ),
    )

    def __post_init__(self, motion_files: tuple[str, ...] | None) -> None:
        super().__post_init__()
        if motion_files is not None:
            self.commands.motion.motion_files = motion_files
        self._set_tracked_body_names(G1_TRACKED_BODY_NAMES)
        self.commands.motion.reference_body_name = "torso_link"

        self.rewards.undesired_contacts.exclude_links = (
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        )
