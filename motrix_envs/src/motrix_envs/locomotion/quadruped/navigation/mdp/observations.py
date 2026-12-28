# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Observation terms for the generic quadruped navigation task."""

import math

import torch

from motrix_env_core.manager.context import ManagerContext


def navigation_state_obs(ctx: ManagerContext, command_name: str) -> torch.Tensor:
    """Emit the navigation state derived by the command term.

    Layout: normalized position error (2), normalized wrapped heading error
    (1), clamped normalized distance (1), reached flag (1).
    """
    navigation = ctx.commands[command_name]
    return torch.cat(
        (
            navigation.position_error / 5.0,
            (navigation.heading_error / math.pi)[:, None],
            torch.clamp(navigation.distance / 5.0, 0.0, 1.0)[:, None],
            navigation.reached[:, None],
        ),
        dim=-1,
    )


__all__ = ["navigation_state_obs"]
