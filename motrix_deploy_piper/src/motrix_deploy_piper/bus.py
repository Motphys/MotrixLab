# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""CAN I/O shared by Piper deployment modes."""

import threading
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from motrix_deploy.errors import ValidationError
from motrix_deploy_piper.config.runtime import PiperArmBusConfig

_MIT_GAINS = ((4.0, 0.8), (6.0, 1.2), (4.0, 0.9), (4.0, 0.5), (6.0, 0.5), (4.0, 0.4))


class PiperArmBus:
    """Single Piper arm on one CAN bus, owned by this plugin.

    Wraps pyAgxArm behind the deployment hardware boundary. Joints 1-6 are in
    radians, and the gripper stroke is in meters.
    """

    def __init__(self, config: PiperArmBusConfig, *, speed_percent: int = 100) -> None:
        self.config = config
        self._speed_percent = speed_percent
        self._lock = threading.RLock()
        self._robot: Any = None
        self._effector: Any = None
        self._motion_mode: str | None = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        try:
            from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config
        except ImportError as error:
            raise ImportError("pyAgxArm is required for the Piper arm. Install the Piper extra") from error
        firmware = getattr(PiperFW, str(self.config.firmware_version).upper(), None) or self.config.firmware_version
        arm_config = create_agx_arm_config(
            robot=ArmModel.PIPER,
            firmeware_version=firmware,
            interface=self.config.interface,
            channel=self.config.can_name,
            bitrate=self.config.bitrate,
        )
        self._robot = AgxArmFactory.create_arm(arm_config)
        try:
            self._robot.connect()
            self._effector = self._robot.init_effector(self._robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        except BaseException:
            self._robot.disconnect()
            raise
        self._connected = True

    def enable(self) -> None:
        """Enable arm output."""
        self._require_connected()
        deadline = time.monotonic() + self.config.connect_timeout_s
        with self._lock:
            while not self._robot.enable():
                if time.monotonic() > deadline:
                    raise RuntimeError("Piper joints did not enable within the connect timeout")
                time.sleep(0.1)
        # Without this every planned/impedance write re-sends a mode switch.
        self._robot.set_auto_set_motion_mode_enabled(False)
        self._motion_mode = None

    def read_position(self) -> tuple[np.ndarray, float] | None:
        """Return angles in radians, gripper stroke in metres, and the oldest CAN timestamp."""
        self._require_connected()
        with self._lock:
            joint = self._robot.get_joint_angles()
            gripper = self._effector.get_gripper_status()
            if joint is None or gripper is None:
                return None
            return np.asarray([*joint.msg[:6], gripper.msg.value]), min(joint.timestamp, gripper.timestamp)

    def flange_pose(self) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Return the flange rotation, position in metres, and its CAN timestamp."""
        self._require_connected()
        with self._lock:
            message = self._robot.get_flange_pose()
            if message is None:
                return None
            x, y, z, roll, pitch, yaw = message.msg
            cr, sr = np.cos(roll), np.sin(roll)
            cp, sp = np.cos(pitch), np.sin(pitch)
            cy, sy_ = np.cos(yaw), np.sin(yaw)
            # pyAgxArm reports extrinsic-XYZ Euler angles: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
            rotation = np.array(
                [
                    [cy * cp, cy * sp * sr - sy_ * cr, cy * sp * cr + sy_ * sr],
                    [sy_ * cp, sy_ * sp * sr + cy * cr, sy_ * sp * cr - cy * sr],
                    [-sp, cp * sr, cp * cr],
                ],
                dtype=np.float64,
            )
            return rotation, np.array([x, y, z], dtype=np.float64), message.timestamp

    def write_joint(self, joints: Sequence[float], gripper_m: float) -> None:
        """Firmware-planned joint-space move (RL write path)."""
        self._require_connected()
        target = np.asarray(joints, dtype=np.float64)
        if target.shape != (6,) or not np.all(np.isfinite(target)):
            raise ValidationError("command.joint_position", "finite six-vector", target)
        with self._lock:
            self._set_motion_mode("j")
            self._robot.set_speed_percent(self._speed_percent)
            self._robot.move_j([float(value) for value in target])
            self._effector.move_gripper_m(value=float(gripper_m), force=self.config.gripper_force)

    def write_mit(self, joints: Sequence[float]) -> None:
        """MIT impedance joint control plus gripper stroke."""
        self._require_connected()
        target = np.asarray(joints, dtype=np.float64)
        if target.shape != (7,) or not np.all(np.isfinite(target)):
            raise ValidationError("command.joint_position", "finite seven-vector", target)
        with self._lock:
            self._set_motion_mode("mit")
            for index, (kp, kd) in enumerate(_MIT_GAINS):
                self._robot.move_mit(
                    joint_index=index + 1,
                    p_des=float(target[index]),
                    v_des=0.0,
                    kp=kp,
                    kd=kd,
                    t_ff=0.0,
                )
            self._effector.move_gripper_m(value=float(target[6]), force=self.config.gripper_force)

    def electronic_emergency_stop(self) -> None:
        """Request the Piper firmware emergency stop."""
        self._require_connected()
        with self._lock:
            self._robot.electronic_emergency_stop()
            self._motion_mode = None

    def disconnect(self) -> None:
        """Disable output and close the transport without commanding a trajectory."""
        if not self._connected:
            return
        with self._lock:
            try:
                try:
                    self._robot.disable()
                finally:
                    self._effector.disable_gripper()
            finally:
                try:
                    self._robot.disconnect()
                finally:
                    self._connected = False

    def _set_motion_mode(self, mode: str) -> None:
        if self._motion_mode == mode:
            return
        self._robot.set_motion_mode(mode)
        self._motion_mode = mode

    def _require_connected(self) -> None:
        if not self._connected or self._robot is None:
            raise RuntimeError("Piper arm bus is not connected")
