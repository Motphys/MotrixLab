# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compile Go2 walking declarations without constructing a training environment."""

import numpy as np
from motrix_robots.unitree import UnitreeGo2Robot

from motrix_deploy.artifact import ControlSpec
from motrix_deploy.profile import DeploymentProfile
from motrix_deploy_tasks.tasks.go2_walk import Go2WalkTaskSpec
from motrix_env_core import registry
from motrix_env_core.manager.observations import FuncObservationCfg, ManagerObservationGroupCfg
from motrix_env_core.mdp.observations import actions_obs, body_joint_pos_rel_obs, body_joint_vel_obs
from motrix_env_core.rl.manager.terminations import FuncTerminationCfg
from motrix_env_core.sim.read import BodyJointPositionQuery, BodyJointVelocityQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_envs.deploy.robot import (
    build_robot_model,
    build_robot_spec,
    read_position_servo_gains,
    resolve_joint_actuators_in_canonical_order,
)
from motrix_envs.locomotion.quadruped.walk.cfg import QuadrupedWalkCfg, fallen
from motrix_envs.locomotion.quadruped.walk.mdp.action import QuadrupedPositionActionCfg
from motrix_envs.locomotion.quadruped.walk.mdp.command import QuadrupedWalkCommandCfg
from motrix_envs.locomotion.quadruped.walk.mdp.observations import (
    phase_obs,
    sensor_obs,
    velocity_obs,
)

GO2_COMMAND_SCALES = {
    "go2-walk-flat": np.ones(3, dtype=np.float32),
    "go2-walk-rough": np.full(3, 0.5, dtype=np.float32),
}


def build_go2_walk_profile(env_name: str) -> DeploymentProfile:
    """Compile standard Manager action, command and observation declarations."""
    env_cfg = registry.make_env_config(env_name)
    if not isinstance(env_cfg, QuadrupedWalkCfg):
        raise TypeError(f"Expected QuadrupedWalkCfg, got {type(env_cfg).__name__}")
    robot_cfg = env_cfg.scene.objs.robot
    if not isinstance(robot_cfg, UnitreeGo2Robot):
        raise TypeError(f"Expected UnitreeGo2Robot, got {type(robot_cfg).__name__}")
    if robot_cfg.actuators is not None and any(actuator.delay_max_lag > 0 for actuator in robot_cfg.actuators.values()):
        raise ValueError("Go2 deployment v1 does not support actuator delay")
    action = env_cfg.action_cfgs()["joints"]
    if not isinstance(action, QuadrupedPositionActionCfg):
        raise TypeError("Go2 deployment requires a QuadrupedPositionActionCfg")
    command_cfg = env_cfg.command_cfgs()["velocity"]
    if not isinstance(command_cfg, QuadrupedWalkCommandCfg):
        raise TypeError("Go2 deployment requires a quadruped QuadrupedWalkCommandCfg")
    policy = env_cfg.observation_cfgs()["policy"]
    termination = env_cfg.termination_cfgs().get("fallen")
    if (
        not isinstance(termination, FuncTerminationCfg)
        or termination.func is not fallen
        or set(termination.params) != {"upvector", "minimum"}
        or termination.params["upvector"] != SensorSelector(names=("upvector",)).values
    ):
        raise ValueError("Go2 deployment v1 requires the standard fallen termination with the upvector sensor")

    model = build_robot_model(robot_cfg)
    robot = build_robot_spec(robot_cfg, key_pose_name=action.key_pose, model=model)
    native_joint_names = tuple(model.joint_names)
    if native_joint_names != tuple(robot.joint_names):
        raise ValueError("Go2 deployment v1 requires body observations in canonical robot joint order")
    _validate_policy_observations(env_cfg, action)
    actuators = resolve_joint_actuators_in_canonical_order(model.actuators, robot.joint_names)
    canonical_names = tuple(actuator.name for actuator in actuators)
    native_actuator_names = tuple(actuator.name for actuator in model.actuators)
    if action.actuators != ActuatorSelector(entity="robot", names=canonical_names) and not (
        action.actuators == ActuatorSelector() and native_actuator_names == canonical_names
    ):
        raise ValueError("Go2 deployment v1 requires actions in canonical robot joint order")
    kp, kd = read_position_servo_gains(model, robot.joint_names)
    action_size = robot.joint_count
    if action_size != 12:
        raise ValueError("Go2 deployment v1 requires twelve joint actions")
    action_scale = action.action_scale
    action_lower = (robot.position_lower - robot.default_joint_position) / action_scale
    action_upper = (robot.position_upper - robot.default_joint_position) / action_scale
    velocity = command_cfg.velocity
    task = Go2WalkTaskSpec(
        action_scale=np.broadcast_to(action_scale, (action_size,)).tolist(),
        command_lower=np.asarray(velocity.lower, dtype=np.float32).tolist(),
        command_upper=np.asarray(velocity.upper, dtype=np.float32).tolist(),
        command_scale=GO2_COMMAND_SCALES[env_name].tolist(),
        feet_phase_offsets=_feet_phase_offsets(command_cfg).tolist(),
        angular_velocity_scale=policy["gyro"].scale,
        joint_velocity_scale=policy["joint_velocity"].scale,
        command_observation_scale=list(policy["command"].params["scales"]),
        standing_phase_offsets=True,
        gait_frequency_hz=command_cfg.gait_frequency,
        gait_schedule_enabled=command_cfg.gait_schedule_enabled,
        gait_schedule_speed_low=command_cfg.gait_schedule_speed_low,
        gait_schedule_speed_high=command_cfg.gait_schedule_speed_high,
        gait_schedule_frequency_low=command_cfg.gait_schedule_frequency_low,
        gait_schedule_frequency_high=command_cfg.gait_schedule_frequency_high,
        gait_schedule_swing_fraction_low=command_cfg.gait_schedule_swing_fraction_low,
        gait_schedule_swing_fraction_high=command_cfg.gait_schedule_swing_fraction_high,
        gait_schedule_smoothing_time_s=command_cfg.gait_schedule_smoothing_time_s,
        gait_schedule_yaw_weight=command_cfg.gait_schedule_yaw_weight,
        gait_schedule_lateral_weight=command_cfg.gait_schedule_lateral_weight,
        standing_threshold=velocity.standing_threshold,
        termination_min_up_z=termination.params["minimum"],
        kp=kp.tolist(),
        kd=kd.tolist(),
        action_lower=action_lower.tolist(),
        action_upper=action_upper.tolist(),
    )
    return DeploymentProfile(
        robot=robot,
        task=task,
        control=ControlSpec(period_s=env_cfg.ctrl_dt, state_timeout_s=0.1),
        observation_size=49,
        action_size=action_size,
    )


def _validate_policy_observations(env_cfg: QuadrupedWalkCfg, action: QuadrupedPositionActionCfg) -> None:
    """Reject encodings that the fixed v1 deployment processor cannot reproduce."""
    group = env_cfg.observation_group_cfgs()["policy"]
    if isinstance(group, ManagerObservationGroupCfg) and group.history_length not in (None, 0):
        raise ValueError("Go2 deployment v1 does not support policy observation history")
    policy = env_cfg.observation_cfgs()["policy"]
    names = ("gyro", "gravity", "joint_position", "joint_velocity", "actions", "command", "phase")
    if tuple(policy) != names:
        raise ValueError(f"Go2 deployment v1 requires ordered policy terms {names}")
    for name, term in policy.items():
        if not isinstance(term, FuncObservationCfg):
            raise ValueError(f"Go2 deployment v1 requires a functional policy term {name!r}")
    if set(policy["command"].params) != {"command_name", "scales"}:
        raise ValueError("Go2 deployment v1 requires velocity command observation parameters")
    robot_cfg = env_cfg.scene.objs.robot
    if robot_cfg.init_key_pose != action.key_pose:
        raise ValueError("Go2 deployment v1 requires observation and action key poses to match")
    joints = JointSelector()
    gyro_name = "gyro"
    up_name = "upvector"
    expected = {
        "gyro": (sensor_obs, {"signal": SensorSelector(names=(gyro_name,)).values, "sign": 1.0}),
        "gravity": (sensor_obs, {"signal": SensorSelector(names=(up_name,)).values, "sign": -1.0}),
        "joint_position": (
            body_joint_pos_rel_obs,
            {"joint_pos": BodyJointPositionQuery(selection=BodySelector()), "defaults": joints.default_position},
        ),
        "joint_velocity": (body_joint_vel_obs, {"dof_vel": BodyJointVelocityQuery(selection=BodySelector())}),
        "actions": (actions_obs, {"action_name": "joints"}),
        "command": (velocity_obs, {"command_name": "velocity", "scales": policy["command"].params["scales"]}),
        "phase": (phase_obs, {"command_name": "velocity"}),
    }
    for name, term in policy.items():
        func, params = expected[name]
        if term.func is not func or term.params != params:
            raise ValueError(f"Go2 deployment v1 does not support policy term {name!r} encoding")
        if term.history_length != 0 or term.clip is not None:
            raise ValueError(f"Go2 deployment v1 does not support policy term {name!r} history or clipping")
        if name not in ("gyro", "joint_velocity") and term.scale != 1.0:
            raise ValueError(f"Go2 deployment v1 does not support extra policy term {name!r} scaling")


def _feet_phase_offsets(command_cfg: QuadrupedWalkCommandCfg) -> np.ndarray:
    offsets = np.zeros(4, dtype=np.float32)
    seen: set[int] = set()
    for pair_index, pair in enumerate(command_cfg.trot_pairs):
        for foot_index in pair:
            if foot_index in seen or not 0 <= foot_index < 4:
                raise ValueError(f"Go2 trot_pairs must cover each foot exactly once, got {command_cfg.trot_pairs}")
            offsets[foot_index] = 0.5 * pair_index
            seen.add(foot_index)
    if seen != set(range(4)):
        raise ValueError(f"Go2 trot_pairs must cover feet [0, 1, 2, 3], got {command_cfg.trot_pairs}")
    return offsets


__all__ = ["build_go2_walk_profile"]
