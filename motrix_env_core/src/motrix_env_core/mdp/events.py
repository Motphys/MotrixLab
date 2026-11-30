# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reusable interval disturbances for manager environments."""

import math
from collections.abc import Mapping

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventTerm
from motrix_env_core.sim.write import AddBodyLinearVelocityWrite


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


@configclass(kw_only=True)
class RootVelocityKickCfg(EventCfg):
    """Add independently sampled world XYZ velocity, not force or impulse.

    ``body`` selects a compiled scene body by its scene-object key. The
    default disturbs XY only; Z is preserved. This adds a delta, unlike
    Holosoma locomotion's absolute XY velocity replacement. Configure the
    interval explicitly on this event and remove it from ``events`` to disable.
    """

    body: str = "robot"
    max_velocity: tuple[float, float, float] = (1.0, 1.0, 0.0)

    def __call__(self, ctx: BuildContext) -> EventTerm:
        if len(self.max_velocity) != 3 or any(not math.isfinite(v) or v < 0 for v in self.max_velocity):
            raise ValueError("RootVelocityKickCfg.max_velocity must contain three finite non-negative amplitudes.")
        if ctx.model is None:
            raise ValueError("RootVelocityKickCfg requires a compiled scene model.")
        root = ctx.model.bodies[self.body].base_link_name
        return EventTerm(
            root_velocity_kick,
            tuple(self.max_velocity),
            sim_writes={"velocity": AddBodyLinearVelocityWrite(bodies=(root,))},
        )


__all__ = ["RootVelocityKickCfg", "root_velocity_kick"]
