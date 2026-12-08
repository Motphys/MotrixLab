# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compile Go2 walking environments into their deployment artifact contract."""

import numpy as np
from motrix_robots.unitree import UnitreeGo2Robot

from motrix_deploy.artifact import ControlSpec
from motrix_deploy.profile import DeploymentProfile
from motrix_deploy_tasks.tasks.go2_walk import Go2WalkTaskSpec
from motrix_env_core import registry
from motrix_envs.deploy.robot import build_robot_model, build_robot_spec, read_position_servo_gains
from motrix_envs.locomotion.quadruped.walk.cfg import QuadrupedWalkEnvCfg

GO2_COMMAND_SCALES = {
    "go2-walk-flat": np.ones(3, dtype=np.float32),
    "go2-walk-rough": np.full(3, 0.5, dtype=np.float32),
}


def build_go2_walk_profile(env_name: str) -> DeploymentProfile:
    """Compile one registered Go2 walking environment into a deployment profile."""
    env = registry.make(env_name, num_envs=1, mode="train")
    env_cfg = env.cfg
    if not isinstance(env_cfg, QuadrupedWalkEnvCfg):
        raise TypeError(f"Expected QuadrupedWalkEnvCfg, got {type(env_cfg).__name__}")
    robot_cfg = env_cfg.scene.objs.robot
    if not isinstance(robot_cfg, UnitreeGo2Robot):
        raise TypeError(f"Expected UnitreeGo2Robot, got {type(robot_cfg).__name__}")
    if env_cfg.control_config.simulate_action_latency:
        raise ValueError("Go2 deployment v1 requires control_config.simulate_action_latency=false")

    model = build_robot_model(robot_cfg)
    robot = build_robot_spec(
        robot_cfg,
        key_pose_name=env_cfg.key_pose_name,
        model=model,
    )
    kp, kd = read_position_servo_gains(model, robot.joint_names)
    action_shape = env.action_space.shape
    observation_shape = env.observation_spec.policy.space.shape
    if len(action_shape) != 1 or len(observation_shape) != 1:
        raise ValueError("Go2 deployment requires flat policy observation and action spaces")
    action_size = action_shape[0]
    observation_size = observation_shape[0]
    if action_size != robot.joint_count:
        raise ValueError("Go2 deployment requires every model actuator to target one canonical robot joint")
    action_scale = env_cfg.control_config.action_scale
    action_lower = env.action_space.low
    action_upper = env.action_space.high
    command_cfg = env_cfg.commands.velocity
    feet_offsets = _feet_phase_offsets(env_cfg)
    task = Go2WalkTaskSpec(
        action_scale=np.broadcast_to(action_scale, (action_size,)).tolist(),
        command_lower=np.asarray(command_cfg.lower, dtype=np.float32).tolist(),
        command_upper=np.asarray(command_cfg.upper, dtype=np.float32).tolist(),
        command_scale=GO2_COMMAND_SCALES[env_name].tolist(),
        feet_phase_offsets=feet_offsets.tolist(),
        angular_velocity_scale=env_cfg.observation.gyro,
        joint_velocity_scale=env_cfg.observation.joint_velocity,
        command_observation_scale=list(env_cfg.observation.command),
        standing_phase_offsets=True,
        gait_frequency_hz=env_cfg.gait_frequency,
        gait_schedule_enabled=env_cfg.gait_schedule_enabled,
        gait_schedule_speed_low=env_cfg.gait_schedule_speed_low,
        gait_schedule_speed_high=env_cfg.gait_schedule_speed_high,
        gait_schedule_frequency_low=env_cfg.gait_schedule_frequency_low,
        gait_schedule_frequency_high=env_cfg.gait_schedule_frequency_high,
        gait_schedule_swing_fraction_low=env_cfg.gait_schedule_swing_fraction_low,
        gait_schedule_swing_fraction_high=env_cfg.gait_schedule_swing_fraction_high,
        gait_schedule_smoothing_time_s=env_cfg.gait_schedule_smoothing_time_s,
        gait_schedule_yaw_weight=env_cfg.gait_schedule_yaw_weight,
        gait_schedule_lateral_weight=env_cfg.gait_schedule_lateral_weight,
        standing_threshold=env_cfg.commands.velocity.standing_threshold,
        termination_min_up_z=env_cfg.termination_min_up_z,
        kp=kp.tolist(),
        kd=kd.tolist(),
        action_lower=action_lower.tolist(),
        action_upper=action_upper.tolist(),
    )
    return DeploymentProfile(
        robot=robot,
        task=task,
        control=ControlSpec(period_s=env_cfg.ctrl_dt, state_timeout_s=0.1),
        observation_size=observation_size,
        action_size=action_size,
    )


def _feet_phase_offsets(env_cfg: QuadrupedWalkEnvCfg) -> np.ndarray:
    offsets = np.zeros(4, dtype=np.float32)
    seen: set[int] = set()
    for pair_index, pair in enumerate(env_cfg.trot_pairs):
        for foot_index in pair:
            if foot_index in seen or not 0 <= foot_index < 4:
                raise ValueError(f"Go2 trot_pairs must cover each foot exactly once, got {env_cfg.trot_pairs}")
            offsets[foot_index] = 0.5 * pair_index
            seen.add(foot_index)
    if seen != set(range(4)):
        raise ValueError(f"Go2 trot_pairs must cover feet [0, 1, 2, 3], got {env_cfg.trot_pairs}")
    return offsets


__all__ = ["build_go2_walk_profile"]
