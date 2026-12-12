# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""BoosterK1 whole-body tracking preset and registration."""

from pathlib import Path

from motrix_robots.booster import BoosterK1

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import SystemCameraCfg
from motrix_env_core.manager import ManagerEnv
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.mdp.rewards import action_rate_reward
from motrix_envs.locomotion.wbt.cfg import WbtEnvCfg, make_wbt_env_cfg

_MOTION_DIR = Path(__file__).parent / "assets" / "motion" / "k1"
_K1_TRACKED_BODY_NAMES = (
    "Trunk",
    "Left_Hip_Roll",
    "Left_Shank",
    "left_foot_link",
    "Right_Hip_Roll",
    "Right_Shank",
    "right_foot_link",
    "Left_Arm_2",
    "Left_Arm_3",
    "left_hand_link",
    "Right_Arm_2",
    "Right_Arm_3",
    "right_hand_link",
)


def make_k1_wbt_cfg(*, motion_files: tuple[str, ...] = ()) -> WbtEnvCfg:
    """Build the complete BoosterK1 tracking task."""
    cfg = make_wbt_env_cfg(
        BoosterK1(),
        tracked_body_names=_K1_TRACKED_BODY_NAMES,
        reference_body_name="Trunk",
        motion_files=motion_files,
        bad_body_names=("left_foot_link", "right_foot_link", "left_hand_link", "right_hand_link"),
        exclude_contact_links=("left_foot_link", "right_foot_link"),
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
    """Track a free-kick reference motion with Booster K1.

    zh_CN: 让 Booster K1 跟踪任意球射门参考动作。
    """
    cfg = make_k1_wbt_cfg(motion_files=(str(_MOTION_DIR / "freekick_shoot_arc_02.npz"),))
    cfg.rewards["action_rate_l2"] = FuncRewardCfg(
        func=action_rate_reward, params={"action_name": "joint_position"}, weight=-0.1
    )
    return cfg


registry.env("k1-wbt-freekick")(ManagerEnv)
