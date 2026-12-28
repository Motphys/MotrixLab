# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Deployment semantics for the fixed-base Piper reaching policy."""

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from motrix_deploy.artifact.schema import TaskSpec
from motrix_deploy.contracts import FloatArray, JointServoCommand, RobotCommand, RobotSpec, RobotState, float32_array
from motrix_deploy.errors import ValidationError
from motrix_deploy.policy import Policy
from motrix_deploy.policy.processing import PolicyProcessor
from motrix_deploy.runtime.context import ControlContext
from motrix_deploy.runtime.control import PolicyController
from motrix_deploy.runtime.lifecycle import ControllerStep
from motrix_deploy.task import DeployTask
from motrix_env_core.input import CommandBinding, InputDevice
from motrix_env_core.math.interpolation import distance_action_scale

OBSERVATION_SIZE = 33
ACTION_SIZE = 6


class PiperReachTaskSpec(TaskSpec):
    task_name: ClassVar[str] = "piper_reach/v1"

    action_scale: list[float]
    joint_velocity_scale: float
    action_smoothing: float = 1.0
    slowdown_radius_m: float | None = None
    stop_action_tolerance_m: float | None = None
    slowdown_exponent: float = 1.0
    hold_action_deadband_m: float = 0.0
    hold_speed_threshold: float = 0.0
    target_tolerance: float
    success_hold_steps: int
    kp: list[float]
    kd: list[float]
    raw_clip: list[list[float]]


@dataclass
class PiperTargetCommand:
    position: FloatArray

    def __post_init__(self) -> None:
        self.position = float32_array(np.asarray(self.position, dtype=np.float32), path="command.position", shape=(3,))


class _ConstantTargetBinding(CommandBinding[PiperTargetCommand]):
    def __init__(self, position: object) -> None:
        self._command = PiperTargetCommand(np.asarray(position, dtype=np.float32))

    def read_command(self, *, batch_size: int = 1) -> PiperTargetCommand:
        del batch_size
        return self._command


class PiperReachPolicyProcessor(PolicyProcessor[PiperTargetCommand]):
    def __init__(self, spec: PiperReachTaskSpec, robot: RobotSpec) -> None:
        if robot.joint_count != ACTION_SIZE:
            raise ValidationError("robot.joint_count", str(ACTION_SIZE), robot.joint_count)
        self.robot = robot
        self._action_scale = _array(spec.action_scale, "task.config.action_scale", (ACTION_SIZE,))
        smoothing = spec.action_smoothing
        if isinstance(smoothing, bool) or not isinstance(smoothing, (int, float)) or not 0.0 < smoothing <= 1.0:
            raise ValidationError("task.config.action_smoothing", "a finite value in (0, 1]", smoothing)
        self._action_smoothing = np.float32(smoothing)
        slowdown_radius = spec.slowdown_radius_m
        stop_tolerance = spec.stop_action_tolerance_m
        if (slowdown_radius is None) != (stop_tolerance is None):
            raise ValidationError(
                "task.config.distance_slowdown",
                "both slowdown_radius_m and stop_action_tolerance_m, or neither",
                (slowdown_radius, stop_tolerance),
            )
        if slowdown_radius is not None and (
            isinstance(slowdown_radius, bool)
            or isinstance(stop_tolerance, bool)
            or not 0.0 <= float(stop_tolerance) < float(slowdown_radius)
        ):
            raise ValidationError(
                "task.config.distance_slowdown", "0 <= stop < radius", (stop_tolerance, slowdown_radius)
            )
        self._slowdown_radius_m = None if slowdown_radius is None else float(slowdown_radius)
        self._stop_action_tolerance_m = None if stop_tolerance is None else float(stop_tolerance)
        self._slowdown_exponent = float(spec.slowdown_exponent)
        deadband = spec.hold_action_deadband_m
        hold_speed = spec.hold_speed_threshold
        if (
            isinstance(deadband, bool)
            or not isinstance(deadband, (int, float))
            or deadband < 0.0
            or isinstance(hold_speed, bool)
            or not isinstance(hold_speed, (int, float))
            or hold_speed < 0.0
        ):
            raise ValidationError("task.config.hold", "non-negative finite values", (deadband, hold_speed))
        self._hold_action_deadband_m = np.float32(deadband)
        self._hold_speed_threshold = np.float32(hold_speed)
        self._last_tool = np.zeros(3, dtype=np.float32)
        self._last_speed = np.float32(0.0)
        self._joint_velocity_scale = spec.joint_velocity_scale
        if not np.isfinite(self._joint_velocity_scale) or self._joint_velocity_scale <= 0.0:
            raise ValidationError("task.config.joint_velocity_scale", "positive finite", self._joint_velocity_scale)
        self._kp = _array(spec.kp, "task.config.kp", (ACTION_SIZE,))
        self._kd = _array(spec.kd, "task.config.kd", (ACTION_SIZE,))
        self._raw_lower, self._raw_upper = _range(spec.raw_clip, "task.config.raw_clip", (ACTION_SIZE,))
        self._previous_action = np.zeros(ACTION_SIZE, dtype=np.float32)
        self._last_joint = robot.default_joint_position.copy()
        self._current_target = np.zeros(3, dtype=np.float32)

    def reset(self, state: RobotState, context: ControlContext[PiperTargetCommand]) -> None:
        self._validate_state(state)
        self.validate_command(context.command)
        self._last_joint = state.joint_position.copy()
        self._last_tool = self._tool_position(state).copy()
        self._last_speed = np.float32(np.linalg.norm(state.joint_velocity))
        self._previous_action.fill(0.0)

    def build_observation(self, state: RobotState, context: ControlContext[PiperTargetCommand]) -> FloatArray:
        self._validate_state(state)
        self.validate_command(context.command)
        tool = self._tool_position(state)
        self._last_joint = state.joint_position.copy()
        self._last_tool = np.asarray(tool, dtype=np.float32).copy()
        self._last_speed = np.float32(np.linalg.norm(state.joint_velocity))
        assert context.command is not None
        target = context.command.position
        self._current_target = target.copy()
        observation = np.concatenate(
            (
                np.sin(state.joint_position),
                np.cos(state.joint_position),
                state.joint_velocity / float(self._joint_velocity_scale),
                tool,
                target,
                target - tool,
                self._previous_action,
            )
        ).astype(np.float32)
        return float32_array(observation, path="observation", shape=(OBSERVATION_SIZE,))

    def process_action(self, action: FloatArray) -> RobotCommand:
        raw = float32_array(action, path="action.raw", shape=(ACTION_SIZE,))
        clipped = np.clip(raw, self._raw_lower, self._raw_upper).astype(np.float32)
        executed = self._previous_action + self._action_smoothing * (clipped - self._previous_action)
        distance = float(np.linalg.norm(self._last_tool - self._current_target))
        if self._slowdown_radius_m is not None and self._stop_action_tolerance_m is not None:
            executed *= float(
                distance_action_scale(
                    distance,
                    stop_tolerance_m=self._stop_action_tolerance_m,
                    slowdown_radius_m=self._slowdown_radius_m,
                    exponent=self._slowdown_exponent,
                )
            )
        elif (
            self._hold_action_deadband_m > 0.0
            and distance <= self._hold_action_deadband_m
            and self._last_speed <= self._hold_speed_threshold
        ):
            executed.fill(0.0)
        target = np.clip(
            self._last_joint + self._action_scale * executed, self.robot.position_lower, self.robot.position_upper
        ).astype(np.float32)
        self._previous_action = executed.copy()
        zeros = np.zeros(ACTION_SIZE, dtype=np.float32)
        return JointServoCommand(
            joint_position=target, joint_velocity=zeros, feedforward_torque=zeros, kp=self._kp, kd=self._kd
        )

    def validate_command(self, command: PiperTargetCommand | None) -> None:
        if not isinstance(command, PiperTargetCommand):
            raise ValidationError("command.type", "PiperTargetCommand", type(command).__name__)

    @staticmethod
    def _tool_position(state: RobotState) -> FloatArray:
        if state.tool_position is None:
            raise ValidationError("state.tool_position", "a bound tool position", None)
        return state.tool_position

    def _validate_state(self, state: RobotState) -> None:
        expected = (ACTION_SIZE,)
        if state.joint_position.shape != expected or state.joint_velocity.shape != expected:
            raise ValidationError("state.joints.shape", str(expected), state.joint_position.shape)


def _array(value: object, path: str, shape: tuple[int, ...]) -> FloatArray:
    return float32_array(np.broadcast_to(np.asarray(value, dtype=np.float32), shape), path=path, shape=shape)


def _range(value: object, path: str, shape: tuple[int, ...]) -> tuple[FloatArray, FloatArray]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValidationError(path, "[lower, upper]", value)
    return _array(value[0], f"{path}[0]", shape), _array(value[1], f"{path}[1]", shape)


class PiperReachDeployTask(DeployTask[PiperTargetCommand]):
    spec_type = PiperReachTaskSpec

    def __init__(
        self,
        spec: PiperReachTaskSpec,
        robot: RobotSpec,
        policy: Policy,
        steps: int | None = None,
        artifact: Any | None = None,
        *,
        settings: dict[str, Any] | None = None,
    ) -> None:
        values = dict(settings or {})
        self._binding = _ConstantTargetBinding(values.pop("target", (0.35, 0.0, 0.50)))
        super().__init__(settings=values)
        self._processor = PiperReachPolicyProcessor(spec, robot)
        self._controller = PolicyController(self._processor, policy, steps)

    def prepare(
        self,
        *,
        simulation: bool,
        device: InputDevice | None = None,
        spawn_pose: str | None = None,
    ) -> CommandBinding[PiperTargetCommand]:
        return self._binding

    def reset(self, state: RobotState) -> None:
        self._controller.reset(state)

    def step(self, state: RobotState, context: ControlContext[PiperTargetCommand]) -> ControllerStep:
        return self._controller.step(state, context)

    def request_stop(self) -> None:
        self._controller.request_stop()

    def validate_command(self, command: PiperTargetCommand | None) -> None:
        self._processor.validate_command(command)
