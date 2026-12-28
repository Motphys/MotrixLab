# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Simulator reset term for the generic quadruped navigation task."""

from collections.abc import Mapping

import torch

from motrix_env_core.manager.context import ManagerContext


def reset_navigation_state(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    defaults: Mapping[str, torch.Tensor],
    writes: Mapping[str, torch.Tensor],
) -> None:
    """Place the base at the spawn pair sampled by the navigation command.

    Runs after the command ``reset`` hook, so each lane's ``spawn_xy`` is the
    world position its target offset was sampled against. Compact-write
    semantics: ``writes`` rows align with ``env_ids``.
    """
    spawn = ctx.commands["navigation"].spawn_xy[env_ids]
    position = writes["position"]
    position[:, 0] = spawn[:, 0]
    position[:, 1] = spawn[:, 1]
    position[:, 2] = defaults["initial_position"][2]
    writes["rotation"][:] = defaults["initial_quaternion"]
    writes["linear_velocity"][:] = 0.0
    writes["angular_velocity"][:] = 0.0
    writes["joints_position"][:] = defaults["default_joint_angles"]
    writes["joints_velocity"][:] = 0.0
    # Visualization-only mocap marker: place the target arrow on the lane's
    # sampled target pose (x, y at ground level, rotated to the target yaw).
    target = ctx.commands["navigation"].target[env_ids]
    marker_pos = writes["target_pos"]
    marker_pos[:, 0] = target[:, 0]
    marker_pos[:, 1] = target[:, 1]
    marker_pos[:, 2] = 0.05
    yaw_half = target[:, 2] * 0.5
    zeros = torch.zeros_like(yaw_half)
    writes["target_rot"][:] = torch.stack((zeros, zeros, yaw_half.sin(), yaw_half.cos()), dim=-1)


__all__ = ["reset_navigation_state"]
