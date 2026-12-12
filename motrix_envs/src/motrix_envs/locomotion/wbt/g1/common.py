# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared G1 whole-body tracking assembly."""

from pathlib import Path

from motrix_robots.unitree import UnitreeG129Dof

from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import SystemCameraCfg
from motrix_envs.locomotion.wbt.cfg import WbtEnvCfg, make_wbt_env_cfg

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


G1_END_EFFECTOR_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)


def make_g1_wbt_cfg(*, motion_files: tuple[str, ...] = ()) -> WbtEnvCfg:
    """Assemble the G1 robot, motion dependencies and tracking recipe."""
    cfg = make_wbt_env_cfg(
        UnitreeG129Dof(),
        tracked_body_names=G1_TRACKED_BODY_NAMES,
        reference_body_name="torso_link",
        motion_files=motion_files,
        bad_body_names=G1_END_EFFECTOR_NAMES,
        exclude_contact_links=(
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        ),
    )
    cfg.sim = SimCfg(dt=0.005, solver_iterations=3)
    cfg.scene.system_camera = SystemCameraCfg(distance=6.0, elevation=-20.0, azimuth=180.0)
    cfg.rewards["action_rate_l2"].weight = -0.5
    return cfg
