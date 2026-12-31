# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""G1 backflip tracking task."""

from motrix_env_core import registry
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_env_core.rl.manager.rewards import FuncRewardCfg
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_envs.locomotion.wbt.cfg import WbtEnvCfg
from motrix_envs.locomotion.wbt.g1.common import (
    G1_END_EFFECTOR_NAMES,
    G1_TRACKED_BODY_NAMES,
    MOTION_DIR,
    make_g1_wbt_cfg,
)
from motrix_envs.locomotion.wbt.mdp.rewards import ee_body_pos_reward


@registry.envcfg("g1-wbt-backflip")
def make_g129dof_wbt_backflip_cfg() -> WbtEnvCfg:
    """Track the bundled G1 backflip reference motion.

    zh_CN: 让 Unitree G1 跟踪内置后空翻参考动作。
    """
    cfg = make_g1_wbt_cfg(motion_files=(str(MOTION_DIR / "backflip.npz"),))
    cfg.render_spacing = 1.5
    # Mixed resets cover flight/landing while 20% practice the full skill.
    # Keep the final reference frame so reaching it trains a standing hold.
    motion = cfg.commands["motion"]
    motion.sampling_mode = "uniform"
    motion.start_at_timestep_zero_prob = 0.2
    motion.hold_at_clip_end = True
    # A light rate penalty must not suppress the launch's rotation signal.
    cfg.rewards["action_rate_l2"].weight = -0.01
    # Landing accuracy is diluted in the all-body mean; track all four EEs in 3D.
    cfg.rewards["motion_ee_body_pos"] = FuncRewardCfg(
        func=ee_body_pos_reward,
        params={
            "body_indices": tuple(G1_TRACKED_BODY_NAMES.index(name) for name in G1_END_EFFECTOR_NAMES),
            "sigma": 0.3,
            "tracked_body_pos": LinkSelector(entity="robot", names=G1_TRACKED_BODY_NAMES).position,
        },
        weight=3.0,
    )
    # Wide angular sigma stays above the whole-body velocity noise floor.
    cfg.rewards["motion_global_body_ang_vel"].params["sigma"] = 3.14
    cfg.rewards["motion_global_ref_orientation_error_exp"].weight = 1.0
    # Meter-scale planar drift needs a non-saturated gradient; relative terms
    # retain near-field precision.
    cfg.rewards["motion_global_ref_position_error_exp"].params["sigma"] = 1.0
    # Under per-step re-anchoring only world-z has a physical position anchor.
    cfg.terminations["bad_ref_z"].params["threshold"] = 0.5
    cfg.terminations["bad_ref_ori"].params["threshold"] = 1.5
    cfg.terminations["bad_body_z"].params.update(
        threshold=0.5,
        body_indices=tuple(
            G1_TRACKED_BODY_NAMES.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")
        ),
    )
    return cfg


registry.env("g1-wbt-backflip")(ManagerBasedRLEnv)
