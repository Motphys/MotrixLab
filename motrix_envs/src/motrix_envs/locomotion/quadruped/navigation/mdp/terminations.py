# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Termination terms for the generic quadruped navigation task."""

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.quaternion import rotate_inverse_components


def tilted_termination(ctx: ManagerContext, base_quat: torch.Tensor, tilt_limit_rad: float) -> torch.Tensor:
    del ctx
    gravity = base_quat.new_zeros(base_quat.shape[0], 3)
    gravity[:, 2] = -1.0
    gx, gy, gz = rotate_inverse_components(base_quat, gravity)
    tilt = torch.atan2(torch.sqrt(gx * gx + gy * gy), gz.abs())
    return tilt > tilt_limit_rad


__all__ = ["tilted_termination"]
