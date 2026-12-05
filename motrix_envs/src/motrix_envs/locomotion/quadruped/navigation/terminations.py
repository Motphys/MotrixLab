# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Termination terms for the generic quadruped navigation task."""

import math

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager import TerminationTerm, TerminationTermCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.math.quaternion import rotate_inverse_components
from motrix_env_core.sim import LinkQuaternionQuery


def tilted_termination(ctx: ManagerContext, base_quat: torch.Tensor, tilt_limit_rad: float) -> torch.Tensor:
    del ctx
    gravity = base_quat.new_zeros(base_quat.shape[0], 3)
    gravity[:, 2] = -1.0
    gx, gy, gz = rotate_inverse_components(base_quat, gravity)
    tilt = torch.atan2(torch.sqrt(gx * gx + gy * gy), gz.abs())
    return tilt > tilt_limit_rad


@configclass(kw_only=True)
class TiltedTerminationCfg(TerminationTermCfg):
    """Terminate when the base tilt from upright exceeds ``tilt_limit_deg``."""

    tilt_limit_deg: float = 75.0
    body: str = "robot"

    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        link = ctx.model.bodies[self.body].base_link_name
        return TerminationTerm(tilted_termination, LinkQuaternionQuery(link=link), math.radians(self.tilt_limit_deg))


__all__ = ["TiltedTerminationCfg"]
