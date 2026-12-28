# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import time

import numpy as np
import pytest

pytest.importorskip("motrix_deploy_piper.config.runtime")
from motrix_deploy_piper.config.runtime import PiperRuntimeConfig  # noqa: E402
from motrix_deploy_piper.robot import ARM_JOINTS, PiperRobot  # noqa: E402

from motrix_deploy.contracts import RobotSpec  # noqa: E402
from motrix_deploy_piper import robot  # noqa: E402


def test_cached_feedback_retains_timestamp_and_close_only_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    timestamp = time.time()
    operations = []

    class FakeBus:
        is_connected = False

        def __init__(self, *args, **kwargs) -> None:
            pass

        def connect(self) -> None:
            self.is_connected = True

        def read_position(self) -> tuple[np.ndarray, float]:
            return np.zeros(7), timestamp

        def flange_pose(self) -> tuple[np.ndarray, np.ndarray, float]:
            return np.eye(3), np.zeros(3), timestamp

        def enable(self) -> None:
            operations.append("enable")

        def electronic_emergency_stop(self) -> None:
            operations.append("stop")

        def disconnect(self) -> None:
            if self.is_connected:
                operations.append("disconnect")
                self.is_connected = False

    monkeypatch.setattr(robot, "PiperArmBus", FakeBus)
    zeros = np.zeros(6, dtype=np.float32)
    ones = np.ones_like(zeros)
    spec = RobotSpec("piper_mount", ARM_JOINTS, zeros, -ones, ones, ones)
    arm = PiperRobot(PiperRuntimeConfig(confirm_control=True), spec)
    arm.acquire_control()
    arm.open()
    initial = arm.read_state()
    arm.enable()
    assert arm.read_state().receive_time_ns == initial.receive_time_ns
    arm.close()
    arm.close()
    assert operations == ["enable", "stop", "disconnect"]
