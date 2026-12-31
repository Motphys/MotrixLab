# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""DexEvt whole-body tracking preset and registration."""

from pathlib import Path

from motrix_robots.dex_evt import DexEvt

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import FlatTerrainCfg, SystemCameraCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_envs.locomotion.wbt.cfg import WbtEnvCfg, make_wbt_env_cfg

_MOTION_DIR = Path(__file__).parent / "assets" / "motion" / "dex_evt"
_DEX_EVT_TRACKED_BODY_NAMES = (
    "pelvis",
    "hip_roll_l_link",
    "knee_pitch_l_link",
    "ankle_roll_l_link",
    "hip_roll_r_link",
    "knee_pitch_r_link",
    "ankle_roll_r_link",
    "waist_pitch_link",
    "shoulder_roll_l_link",
    "elbow_pitch_l_link",
    "left_tcp_link",
    "shoulder_roll_r_link",
    "elbow_pitch_r_link",
    "right_tcp_link",
)


def make_dex_evt_wbt_cfg(*, motion_files: tuple[str, ...] = ()) -> WbtEnvCfg:
    """Build the complete DexEvt tracking task."""
    cfg = make_wbt_env_cfg(
        DexEvt(),
        tracked_body_names=_DEX_EVT_TRACKED_BODY_NAMES,
        reference_body_name="waist_pitch_link",
        motion_files=motion_files,
        bad_body_names=("ankle_roll_l_link", "ankle_roll_r_link", "elbow_pitch_l_link", "elbow_pitch_r_link"),
        exclude_contact_links=("ankle_roll_l_link", "ankle_roll_r_link"),
    )
    cfg.actions["joint_position"] = JointPositionActionCfg(
        action_scale=1.0,
        action_scales_by_effort_limit_over_p_gain=False,
    )
    cfg.sim = SimCfg(dt=0.005, solver_iterations=6, solver_tolerance=1e-4)
    cfg.scene.system_camera = SystemCameraCfg(distance=7.0, elevation=-20.0, azimuth=180.0)
    cfg.scene.objs.floor = FlatTerrainCfg(material="mat_ground", friction=(0.8, 0.005, 0.0001))
    cfg.rewards["motion_global_ref_position_error_exp"].weight = 2.0
    cfg.rewards["action_rate_l2"].weight = -0.75
    cfg.render_spacing = 1.5
    return cfg


@registry.envcfg("dex-evt-wbt-dance")
def make_dex_evt_wbt_dance_cfg() -> WbtEnvCfg:
    """Track a bundled dance reference motion with Dex-EVT.

    zh_CN: 让 Dex-EVT 跟踪内置舞蹈参考动作。
    """
    return make_dex_evt_wbt_cfg(motion_files=(str(_MOTION_DIR / "dance1_easy.npz"),))


registry.env("dex-evt-wbt-dance")(ManagerBasedRLEnv)
