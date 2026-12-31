# Copyright Motphys Technology Co., Ltd. 2025, 2027
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

from motrix_robots.piper import PiperArm, build_workbench_scene

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.rl.direct import DirectRLEnvCfg


def _training_scene() -> SceneCfg:
    scene = build_workbench_scene()
    scene.objs.robot = PiperArm()
    return scene


@registry.envcfg("piper-reach")
@configclass
class PiperReachCfg(DirectRLEnvCfg):
    """Six-axis Piper reaches and holds a random 3-D target.

    zh_CN: 控制六轴 Piper 机械臂到达随机三维目标位置并保持。
    """

    scene: SceneCfg = _training_scene()
    sim: SimCfg = SimCfg(dt=0.01)
    ctrl_dt: float = 0.01
    max_episode_seconds: float = 8.0
    render_spacing: float = 1.5
    action_scale: float = 0.025
    joint_velocity_scale: float = 5.0
    action_smoothing: float = 0.25
    # Workbench bounds in Piper base coordinates.
    table_top_z: float = 0.17
    table_x_range: tuple[float, float] = (0.05, 0.76)
    table_y_range: tuple[float, float] = (-0.50, 0.50)
    table_safety_margin: float = 0.04
    target_x_range: tuple[float, float] = (0.15, 0.58)
    target_y_range: tuple[float, float] = (-0.30, 0.30)
    target_z_range: tuple[float, float] = (0.23, 0.62)
    target_base_radius_min: float = 0.18
    target_base_radius_max: float = 0.60
    target_move_distance_min: float = 0.04
    target_move_distance_max: float = 0.40
    near_target_fraction: float = 0.50
    # Curriculum: start with short, easy reaches and expand to the full workspace.
    curriculum_start_fraction: float = 0.80
    curriculum_reset_count: int = 2000
    domain_randomization: bool = True
    joint_damping_randomization: float = 0.10
    joint_friction_randomization: float = 0.10
    mass_randomization: float = 0.05
    action_delay_min_ms: float = 0.0
    action_delay_max_ms: float = 20.0
    action_noise_min: float = 0.005
    action_noise_max: float = 0.02
    target_noise_min_m: float = 0.002
    target_noise_max_m: float = 0.005
    handeye_translation_noise_m: float = 0.003
    near_target_move_distance_max: float = 0.18
    # Slow near the target and stop inside the success tolerance.
    slowdown_radius_m: float = 0.05
    stop_action_tolerance_m: float = 0.005
    slowdown_exponent: float = 1.0
    hold_action_deadband_m: float = 0.005
    target_tolerance: float = 0.015
    hold_speed_threshold: float = 0.10
    unstable_near_target_penalty: float = 1.0
    success_hold_steps: int = 25
    resample_on_success: bool = False
    distance_reward_scale: float = 0.12
    fine_distance_reward_scale: float = 0.03
    fine_distance_reward_weight: float = 1.5
    progress_reward_weight: float = 10.0
    reach_reward: float = 2.0
    hold_reward: float = 3.0
    success_bonus: float = 12.0
    table_violation_penalty: float = 10.0
    action_penalty: float = 0.001
    action_rate_penalty: float = 0.08
    near_target_action_penalty: float = 0.03
    velocity_penalty: float = 0.002
    near_target_velocity_penalty: float = 0.20

    def for_play(self) -> "PiperReachCfg":
        cfg = deepcopy(self)
        cfg.domain_randomization = False
        cfg.resample_on_success = True
        return cfg
