# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math

import torch


def distance_action_scale(
    distance_m: torch.Tensor | float,
    *,
    stop_tolerance_m: float,
    slowdown_radius_m: float,
    exponent: float = 1.0,
) -> torch.Tensor:
    """Scale residual joint actions down continuously near the Cartesian target."""
    if not 0.0 <= stop_tolerance_m < slowdown_radius_m:
        raise ValueError("expected 0 <= stop_tolerance_m < slowdown_radius_m")
    if not math.isfinite(exponent) or exponent <= 0.0:
        raise ValueError("expected exponent > 0")
    distance = torch.as_tensor(distance_m, dtype=torch.float32)
    scale = (distance - stop_tolerance_m) / (slowdown_radius_m - stop_tolerance_m)
    return scale.clamp(0.0, 1.0).pow(exponent)
