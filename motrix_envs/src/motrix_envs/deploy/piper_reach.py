# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compile the Piper reach environment into the deployment contract."""

import numpy as np
from motrix_robots.piper import piper_model_spec

from motrix_deploy.artifact.schema import ControlSpec
from motrix_deploy.contracts import RobotSpec
from motrix_deploy.profile import DeploymentProfile
from motrix_deploy_tasks.tasks.piper_reach import ACTION_SIZE, OBSERVATION_SIZE, PiperReachTaskSpec
from motrix_env_core import registry


def build_piper_reach_profile(env_name: str) -> DeploymentProfile:
    """Compile ``piper-reach`` using the same profile boundary as Go2."""
    env_cfg = registry.make_env_config(env_name)
    model = piper_model_spec()
    robot = RobotSpec(
        base_link_name="piper_mount",
        joint_names=model.joint_names,
        default_joint_position=np.zeros(len(model.joint_names), dtype=np.float32),
        position_lower=np.asarray(model.position_lower, dtype=np.float32),
        position_upper=np.asarray(model.position_upper, dtype=np.float32),
        torque_limit=np.asarray(model.torque_limit, dtype=np.float32),
    )
    task = PiperReachTaskSpec(
        action_scale=np.full(6, env_cfg.action_scale, dtype=np.float32).tolist(),
        joint_velocity_scale=env_cfg.joint_velocity_scale,
        action_smoothing=env_cfg.action_smoothing,
        slowdown_radius_m=env_cfg.slowdown_radius_m,
        stop_action_tolerance_m=env_cfg.stop_action_tolerance_m,
        slowdown_exponent=env_cfg.slowdown_exponent,
        hold_action_deadband_m=env_cfg.hold_action_deadband_m,
        hold_speed_threshold=env_cfg.hold_speed_threshold,
        target_tolerance=env_cfg.target_tolerance,
        success_hold_steps=env_cfg.success_hold_steps,
        kp=list(model.kp),
        kd=list(model.kd),
        raw_clip=[[-1.0] * 6, [1.0] * 6],
    )
    return DeploymentProfile(
        robot=robot,
        task=task,
        control=ControlSpec(period_s=env_cfg.ctrl_dt, state_timeout_s=0.1),
        observation_size=OBSERVATION_SIZE,
        action_size=ACTION_SIZE,
    )


__all__ = ["build_piper_reach_profile"]
