# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Walking-specific observation functions; groups are declared in the task cfg."""

import torch

from motrix_env_core.manager.context import ManagerContext


def sensor_obs(ctx: ManagerContext, signal: torch.Tensor, sign: float = 1.0) -> torch.Tensor:
    return signal * sign


def velocity_obs(ctx: ManagerContext, command_name: str, scales: tuple[float, float, float]) -> torch.Tensor:
    command = ctx.commands[command_name].command
    return command * command.new_tensor(scales)


def phase_obs(ctx: ManagerContext, command_name: str) -> torch.Tensor:
    return ctx.commands[command_name].feet_phase
