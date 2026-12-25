# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field

from motrix_deploy.config import HardwareRuntimeCfg


@dataclass
class PiperArmBusConfig:
    """pyAgxArm transport and gripper settings for one arm."""

    can_name: str = "can0"
    firmware_version: str = "V189"
    interface: str = "socketcan"
    bitrate: int = 1_000_000
    gripper_force: float = 1.0
    connect_timeout_s: float = 5.0


@dataclass
class PiperRuntimeConfig(HardwareRuntimeCfg):
    backend: str = "piper_can"
    transport: PiperArmBusConfig = field(default_factory=PiperArmBusConfig)
    speed_percent: int = 10
    tip_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.145)
    policy_position_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.17)
    gripper_open_m: float = 0.08
    confirm_control: bool = False
