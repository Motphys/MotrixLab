# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""BoosterK1 whole-body tracking preset and registration."""

from pathlib import Path

from motrix_robots.booster import BoosterK1

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import SystemCameraCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_env_core.rl.manager.rewards import FuncRewardCfg
from motrix_env_core.rl.mdp.rewards import action_rate_reward
from motrix_envs.locomotion.wbt.cfg import WbtEnvCfg, make_wbt_env_cfg

_MOTION_DIR = Path(__file__).parent / "assets" / "motion" / "k1"
_K1_TRACKED_BODY_NAMES = (
    "trunk",
    "left_hip_roll_link",
    "left_knee_pitch_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_pitch_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "left_elbow_pitch_link",
    "left_elbow_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_pitch_link",
    "right_elbow_yaw_link",
)


def make_k1_wbt_cfg(*, motion_files: tuple[str, ...] = ()) -> WbtEnvCfg:
    """Build the complete BoosterK1 tracking task."""
    cfg = make_wbt_env_cfg(
        BoosterK1(),
        tracked_body_names=_K1_TRACKED_BODY_NAMES,
        reference_body_name="trunk",
        motion_files=motion_files,
        bad_body_names=("left_ankle_roll_link", "right_ankle_roll_link", "left_elbow_yaw_link", "right_elbow_yaw_link"),
        exclude_contact_links=("left_ankle_roll_link", "right_ankle_roll_link"),
    )
    # Clips span large offsets from the handoff pose: direct scaling preserves
    # the reachable range, while MJCF actuator force ranges enforce torque limits.
    cfg.actions["joint_position"] = JointPositionActionCfg(
        action_scale=1.0,
        action_scales_by_effort_limit_over_p_gain=False,
    )
    cfg.sim = SimCfg(dt=0.005, solver_iterations=6, solver_tolerance=1e-4)
    cfg.scene.system_camera = SystemCameraCfg(distance=6.0, elevation=-20.0, azimuth=180.0)
    return cfg


@registry.envcfg("k1-wbt-freekick")
def make_k1_wbt_freekick_cfg() -> WbtEnvCfg:
    """Track a push-shot reference motion with Booster K1.

    zh_CN: 让 Booster K1 跟踪推射参考动作。
    """
    cfg = make_k1_wbt_cfg(motion_files=(str(_MOTION_DIR / "shoot_right_pushshot.npz"),))
    cfg.rewards["action_rate_l2"] = FuncRewardCfg(
        func=action_rate_reward, params={"action_name": "joint_position"}, weight=-0.1
    )
    return cfg


registry.env("k1-wbt-freekick")(ManagerBasedRLEnv)
