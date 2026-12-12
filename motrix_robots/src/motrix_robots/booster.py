# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import KeyPoseCfg, MjcfFileCfg, SiteCfg
from motrix_robots.humanoid import HumanoidRobotCfg

BOOSTER_K1_ASSET_DIR = Path(__file__).parent / "assets" / "k1"
K1_22DOF_MJCF = BOOSTER_K1_ASSET_DIR / "k1_22dof.xml"


@configclass(kw_only=True)
class BoosterK1(HumanoidRobotCfg):
    """Built-in Booster K1 22-DOF humanoid robot configuration."""

    model: MjcfFileCfg = MjcfFileCfg(
        file=K1_22DOF_MJCF,
        sites=[
            SiteCfg(name="left_foot", parent_link_name="left_ankle_roll_link", position=(0.026, 0.0, -0.038)),
            SiteCfg(name="right_foot", parent_link_name="right_ankle_roll_link", position=(0.026, 0.0, -0.038)),
        ],
    )
    base_link_name: str = "trunk"
    left_foot_link_name: str = "left_ankle_roll_link"
    right_foot_link_name: str = "right_ankle_roll_link"
    key_pose: KeyPoseCfg = KeyPoseCfg(
        joint_names=[
            "aahead_yaw_joint",
            "aahead_pitch_joint",
            "aaleft_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_elbow_pitch_joint",
            "left_elbow_yaw_joint",
            "aaright_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_elbow_pitch_joint",
            "right_elbow_yaw_joint",
            "left_hip_pitch_joint",
            "left_hip_roll_joint",
            "left_hip_yaw_joint",
            "left_knee_pitch_joint",
            "left_ankle_pitch_joint",
            "left_ankle_roll_joint",
            "right_hip_pitch_joint",
            "right_hip_roll_joint",
            "right_hip_yaw_joint",
            "right_knee_pitch_joint",
            "right_ankle_pitch_joint",
            "right_ankle_roll_joint",
        ],
        poses={
            "default": [
                0.0,
                0.0,
                0.068,
                -1.296,
                0.533,
                -0.487,
                0.030,
                1.317,
                0.437,
                0.435,
                -0.30,
                0.0,
                0.0,
                0.60,
                -0.30,
                0.0,
                -0.30,
                0.0,
                0.0,
                0.60,
                -0.30,
                0.0,
            ]
        },
    )
