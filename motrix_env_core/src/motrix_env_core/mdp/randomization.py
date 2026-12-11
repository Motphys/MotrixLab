# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Opt-in functional dynamics randomization for compact simulator-reset rows.

Function parameters declare read-only nominal model inputs and selected writes.
Inertia dispatch prepares and validates its own derived moments on every call;
all samples are absolute values, never compounded effective runtime parameters.
"""

from typing import Literal

import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.math.inertia import (
    prepare_inertia_randomization,
    randomize_inertia,
    validate_inertia_randomization_ranges,
)


def _inertia_nominal(value: torch.Tensor) -> torch.Tensor:
    if value.ndim != 2 or value.shape[1] != 6:
        raise ValueError("Nominal inertia must have shape (L, 6).")
    return value.to(dtype=torch.float32).clone()


def randomize_parameter(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    output: torch.Tensor,
    nominal: torch.Tensor,
    ranges: tuple[float, float],
    operation: Literal["scale", "abs"] = "scale",
) -> None:
    """Uniform sampling; scaled vector components share one scale per target."""
    if operation == "abs":
        output.copy_(ranges[0] + (ranges[1] - ranges[0]) * ctx.rand.uniform_like(output))
    else:
        shape = (env_ids.numel(), nominal.shape[0]) + (1,) * (nominal.ndim - 1)
        unit = ctx.rand.uniform(shape, dtype=output.dtype, device=output.device)
        output.copy_(nominal * (ranges[0] + (ranges[1] - ranges[0]) * unit))


def randomize_contact_impedance(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    output: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> None:
    output.copy_(lower + (upper - lower) * ctx.rand.uniform_like(output))


def randomize_link_inertia(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    output: torch.Tensor,
    nominal: torch.Tensor,
    log_range: tuple[float, float],
    shear_range: tuple[float, float],
) -> None:
    """Prepare, validate and sample selected inertias without mutating nominal values."""
    second_moment = prepare_inertia_randomization(_inertia_nominal(nominal))
    validate_inertia_randomization_ranges(second_moment, log_range, shear_range)
    shape = (env_ids.numel(), second_moment.shape[0], 3)
    log_scale = ctx.rand.uniform(shape, dtype=output.dtype, device=output.device)
    shear = ctx.rand.uniform(shape, dtype=output.dtype, device=output.device)
    log_scale = log_range[0] + (log_range[1] - log_range[0]) * log_scale
    shear = shear_range[0] + (shear_range[1] - shear_range[0]) * shear
    output.copy_(randomize_inertia(second_moment, log_scale, shear))
