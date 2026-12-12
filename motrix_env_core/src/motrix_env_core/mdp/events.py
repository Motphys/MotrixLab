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
    max_velocity: tuple[float, float, float],
) -> None:
    """Add a world-frame velocity delta; preserve axes with zero amplitude."""
    out = sim_writes["velocity"]
    # The backend adds this delta directly to current velocity; no state read.
    # Static amplitudes follow the backend output, not Torch's default device.
    out.copy_((ctx.rand.uniform_like(out) * 2.0 - 1.0) * out.new_tensor(max_velocity))


__all__ = ["root_velocity_kick"]
