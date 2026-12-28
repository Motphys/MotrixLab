# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from motrix_deploy.runtime.factory import RuntimeCreateContext
from motrix_deploy.runtime.hardware import HardwareRuntime
from motrix_deploy_piper.config.runtime import PiperRuntimeConfig
from motrix_deploy_piper.robot import PiperRobot


def create_runtime(config: PiperRuntimeConfig, context: RuntimeCreateContext) -> HardwareRuntime:
    return HardwareRuntime(PiperRobot(config, context.robot))
