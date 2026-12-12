# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Explicit state-reset and dynamics-randomization functions for humanoid walk."""

from collections.abc import Mapping

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.sim.terrain import HeightFieldGrid, heightfield_lookup
from motrix_envs.locomotion.humanoid.walk_manager_mdp.command import _uniform_range


def reset_walk_state(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    initial_position: torch.Tensor,
    initial_quaternion: torch.Tensor,
    default_joint_position: torch.Tensor,
    heightfield: HeightFieldGrid,
    spawn_xy_range: float,
    writes: Mapping[str, torch.Tensor],
) -> None:
    """Write compact reset rows, lifting rough spawns above a nine-point grid.

    ``default_joint_position`` is the model's initial joint pose, independently
    of the named ``default`` pose used as the action offset.
    """
    position = writes["position"]
    position[:] = initial_position
    if spawn_xy_range > 0.0:
        count = env_ids.numel()
        x = _uniform_range(
            ctx.rand.uniform((count,), dtype=initial_position.dtype, device=initial_position.device),
            -spawn_xy_range,
            spawn_xy_range,
        )
        y = _uniform_range(
            ctx.rand.uniform((count,), dtype=initial_position.dtype, device=initial_position.device),
            -spawn_xy_range,
            spawn_xy_range,
        )
        offsets = torch.tensor([-0.15, 0.0, 0.15], dtype=torch.float64, device=initial_position.device)
        xs = x.double()[:, None] + offsets[None, :]
        ys = y.double()[:, None] + offsets[None, :]
        xs9 = xs[:, :, None].expand(-1, -1, 3).reshape(-1)
        ys9 = ys[:, None, :].expand(-1, 3, -1).reshape(-1)
        ground = heightfield_lookup(heightfield, xs9, ys9).view(count, 9).max(dim=1).values
        position[:, 0] = x
        position[:, 1] = y
        position[:, 2] = (initial_position[2].double() + ground).to(position.dtype)
    writes["rotation"][:] = initial_quaternion
    writes["linear_velocity"][:] = 0.0
    writes["angular_velocity"][:] = 0.0
    writes["joints_position"][:] = default_joint_position
    writes["joints_velocity"][:] = 0.0


def randomize_walk_scale(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal: torch.Tensor,
    scale_range: tuple[float, float],
    output: torch.Tensor,
) -> None:
    """Independently scale nominal scalar parameters on each selected column."""
    u = ctx.rand.uniform((env_ids.numel(), nominal.numel()), dtype=nominal.dtype, device=nominal.device)
    output[:] = nominal * _uniform_range(u, *scale_range)


def randomize_walk_friction(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal: torch.Tensor,
    scale_range: tuple[float, float],
    output: torch.Tensor,
) -> None:
    """Apply one ratio per reset row to all three ground friction components."""
    u = ctx.rand.uniform((env_ids.numel(), 1), dtype=nominal.dtype, device=nominal.device)
    output[:, 0] = nominal * _uniform_range(u, *scale_range)


def randomize_walk_base_mass(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal: torch.Tensor,
    offset_range: tuple[float, float],
    output: torch.Tensor,
) -> None:
    """Add a sampled offset to the nominal single base-link mass."""
    u = ctx.rand.uniform((env_ids.numel(), 1), dtype=nominal.dtype, device=nominal.device)
    output[:] = nominal + _uniform_range(u, *offset_range)


def randomize_walk_base_com(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal: torch.Tensor,
    noise: tuple[float, float, float],
    output: torch.Tensor,
) -> None:
    """Offset nominal base COM independently within each configured axis width."""
    u = ctx.rand.uniform((env_ids.numel(), 3), dtype=nominal.dtype, device=nominal.device)
    width = torch.tensor(noise, dtype=nominal.dtype, device=nominal.device)
    output[:, 0] = nominal + _uniform_range(u, -1.0, 1.0) * width
