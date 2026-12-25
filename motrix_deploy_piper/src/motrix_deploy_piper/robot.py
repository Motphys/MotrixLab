# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import time

import numpy as np

from motrix_deploy.contracts import (
    HealthStatus,
    JointControlMode,
    JointServoCommand,
    RobotCapabilities,
    RobotCommand,
    RobotSpec,
    RobotState,
)
from motrix_deploy.robot.interface import RobotInterface
from motrix_deploy_piper.bus import PiperArmBus
from motrix_deploy_piper.config.runtime import PiperRuntimeConfig

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))


class PiperRobot(RobotInterface):
    """Six-joint deployment adapter using firmware-planned position commands."""

    def __init__(self, config: PiperRuntimeConfig, spec: RobotSpec) -> None:
        if not 1 <= config.speed_percent <= 100 or not 0 <= config.gripper_open_m <= 0.08:
            raise ValueError("Piper speed or gripper opening is outside the supported range")
        self._config = config
        self._spec = spec
        self._bus = PiperArmBus(config.transport, speed_percent=config.speed_percent)
        self._tip_offset = np.asarray(config.tip_offset_m)
        self._policy_offset = np.asarray(config.policy_position_offset_m)
        self._state: RobotState | None = None
        self._stopped = True
        self._clock_offset_ns = 0
        self._capabilities = RobotCapabilities(
            control_modes=(JointControlMode.SERVO,),
            state_fields=frozenset({"joint_position", "joint_velocity", "base_orientation_xyzw", "tool_position"}),
            requires_enable=True,
            stop_semantics="electronic_emergency_stop",
        )

    @property
    def spec(self) -> RobotSpec:
        return self._spec

    @property
    def capabilities(self) -> RobotCapabilities:
        return self._capabilities

    def acquire_control(self) -> None:
        if not self._config.confirm_control:
            raise ValueError("Piper hardware requires runtime.confirm_control=true")

    def open(self) -> None:
        self._state = None
        self._clock_offset_ns = time.monotonic_ns() - time.time_ns()
        self._bus.connect()
        deadline = time.monotonic() + self._config.transport.connect_timeout_s
        try:
            while self._state is None:
                self._refresh()
                if self._state is not None:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Piper did not receive initial CAN feedback")
                time.sleep(0.01)
        except BaseException:
            self.close()
            raise

    def enable(self) -> None:
        self._stopped = False
        self._bus.enable()

    def read_state(self) -> RobotState:
        self._refresh()
        if self._state is None:
            raise TimeoutError("Piper has no joint and flange feedback")
        return self._state

    def _refresh(self) -> None:
        joint = self._bus.read_position()
        flange = self._bus.flange_pose()
        if joint is None or flange is None:
            return
        position, joint_time = joint
        rotation, origin, flange_time = flange
        timestamp = int(min(joint_time, flange_time) * 1e9) + self._clock_offset_ns
        previous = self._state
        if timestamp < 0 or (previous is not None and timestamp <= previous.receive_time_ns):
            return
        position = position[:6].astype(np.float32)
        velocity = (
            np.zeros(6, dtype=np.float32)
            if previous is None
            else (position - previous.joint_position) / ((timestamp - previous.receive_time_ns) / 1e9)
        )
        self._state = RobotState(
            sample_time_ns=timestamp,
            receive_time_ns=timestamp,
            joint_position=position,
            joint_velocity=velocity,
            base_orientation_xyzw=np.array([0, 0, 0, 1], dtype=np.float32),
            base_angular_velocity=np.zeros(3, dtype=np.float32),
            base_linear_acceleration=np.zeros(3, dtype=np.float32),
            tool_position=(origin + rotation @ self._tip_offset + self._policy_offset).astype(np.float32),
        )

    def write_command(self, command: RobotCommand) -> None:
        if self._stopped:
            raise RuntimeError("Piper output is disabled")
        if not isinstance(command, JointServoCommand):
            raise ValueError("Piper firmware requires a joint servo command")
        target = np.clip(command.joint_position, self.spec.position_lower, self.spec.position_upper)
        self._bus.write_joint(target, self._config.gripper_open_m)

    def health(self) -> HealthStatus:
        if not self._bus.is_connected or self._state is None:
            return HealthStatus(False, "Piper feedback is unavailable", 0)
        return HealthStatus(True, "", self._state.receive_time_ns)

    def stop(self) -> None:
        if self._bus.is_connected and not self._stopped:
            try:
                self._bus.electronic_emergency_stop()
            finally:
                self._stopped = True

    def close(self) -> None:
        try:
            self.stop()
        finally:
            self._bus.disconnect()
            self._state = None
