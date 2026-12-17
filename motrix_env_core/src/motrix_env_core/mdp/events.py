# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reusable interval disturbances for manager environments."""

from collections.abc import Mapping

import torch

from motrix_env_core.manager.context import ManagerContext


def root_velocity_kick(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    max_velocity: tuple[float, float, float] | torch.Tensor,
) -> None:
    """Add a world-frame velocity delta scaled by an XYZ tuple or a bound tensor."""
    out = sim_writes["velocity"]
    # The backend adds this delta directly to current velocity; no state read.
    delta = ctx.rand.uniform_like(out) * 2.0 - 1.0
    if isinstance(max_velocity, torch.Tensor):
        out.copy_(delta * max_velocity)
        return

    # Fill in the output dtype without uploading a host tensor on every kick.
    for component, amplitude in zip(out.unbind(-1), max_velocity, strict=True):
        component.fill_(amplitude)
    out.mul_(delta)


__all__ = ["root_velocity_kick"]
