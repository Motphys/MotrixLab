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
        raise ValueError("Nominal inertia must have shape (L, 6); retain the link axis with tuple selector names.")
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
    """Sample compact reset rows with an explicit, retained target axis.

    ``output`` has shape ``(K, T, *components)``, where K is the number of
    selected environments and T is the number of targets. In ``scale`` mode,
    ``nominal`` has shape ``(T, *components)``; each environment/target pair
    draws one scale shared by all its components. For example, link masses
    use ``(T,)`` and link COMs use ``(T, 3)`` nominal tensors.

    Single targets must retain T=1: bind both the model query and Write with
    a collection selector such as ``LinkSelector(names=("pelvis",))``, not
    ``names="pelvis"``. A one-dimensional nominal tensor means multiple
    scalar targets, never one vector target; shape cannot disambiguate them.

    ``abs`` mode samples every output component independently and does not
    read ``nominal`` (an empty tensor may be supplied). Its output still
    retains the target axis. Inputs are borrowed read-only; output rows are
    already compact and must not be indexed again by ``env_ids``.
    """
    if operation == "abs":
        output.copy_(ranges[0] + (ranges[1] - ranges[0]) * ctx.rand.uniform_like(output))
    else:
        shape = (env_ids.numel(), nominal.shape[0]) + (1,) * (nominal.ndim - 1)
        unit = ctx.rand.uniform(shape, dtype=output.dtype)
        output.copy_(nominal * (ranges[0] + (ranges[1] - ranges[0]) * unit))


def randomize_parameter_offset(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    nominal: torch.Tensor,
    amplitude: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Add independent uniform component offsets to read-only nominal values.

    ``output`` has compact shape ``(K, T, *components)`` and ``nominal`` has
    shape ``(T, *components)``. Keep the target axis even for one target by
    binding collection selectors, such as ``LinkSelector(names=("pelvis",))``.
    ``amplitude`` broadcasts to the output shape and gives symmetric offset
    bounds: each component samples independently within ``[-amplitude, amplitude]``.
    Every call starts from nominal values, never previous effective parameters.
    """
    output.copy_(nominal + (2.0 * ctx.rand.uniform_like(output) - 1.0) * amplitude)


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
    moments: torch.Tensor,
    axes: torch.Tensor,
    nominal: torch.Tensor,
    log_range: tuple[float, float],
    shear_range: tuple[float, float],
) -> None:
    """Sample moments ``(K, T, 3)`` and xyzw axes ``(K, T, 4)`` from nominal ``(T, 6)``.

    T is always a retained link axis, including single-link collections:
    use ``LinkSelector(names=("pelvis",))`` for the nominal and both outputs.
    Scalar link selections with nominal shape ``(6,)`` are not supported.
    Preparation and physical validation never mutate the borrowed nominal.
    """
    second_moment = prepare_inertia_randomization(_inertia_nominal(nominal))
    validate_inertia_randomization_ranges(second_moment, log_range, shear_range)
    shape = (env_ids.numel(), second_moment.shape[0], 3)
    log_scale = ctx.rand.uniform(shape, dtype=moments.dtype)
    shear = ctx.rand.uniform(shape, dtype=moments.dtype)
    log_scale = log_range[0] + (log_range[1] - log_range[0]) * log_scale
    shear = shear_range[0] + (shear_range[1] - shear_range[0]) * shear
    sampled_moments, sampled_axes = randomize_inertia(second_moment, log_scale, shear)
    moments.copy_(sampled_moments)
    axes.copy_(sampled_axes)
