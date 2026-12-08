# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Opt-in dynamics randomization terms for Manager simulator resets.

Each term writes absolute values for the compact reset rows, on every simulator
reset (including sim-only resets). Scale terms always start from a declared
nominal ModelQuery, never from the previously randomized effective value.
Each term declares its nominal query from its own targets; Manager collects
these inputs automatically before building events. Add terms to ``cfg.events``;
their mode defaults to ``reset``. No task enables these terms implicitly.
"""

import math
from collections.abc import Mapping

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventTerm
from motrix_env_core.math.inertia import (
    prepare_inertia_randomization,
    randomize_inertia,
    validate_inertia_randomization_ranges,
)
from motrix_env_core.sim.model import (
    ActuatorForceRangeQuery,
    GeomContactResponseQuery,
    JointArmatureQuery,
    JointDampingQuery,
    JointFrictionLossQuery,
    LinkInertiaQuery,
    ModelQuery,
)
from motrix_env_core.sim.write import (
    ActuatorForceRangeWrite,
    GeomContactImpedanceWrite,
    GeomContactResponseWrite,
    JointArmatureWrite,
    JointDampingWrite,
    JointFrictionLossWrite,
    LinkInertiaWrite,
)


def _range(bounds: tuple[float, float], *, minimum: float, strict: bool = False) -> None:
    lo, hi = bounds
    if (
        not math.isfinite(lo)
        or not math.isfinite(hi)
        or hi > torch.finfo(torch.float32).max
        or lo > hi
        or lo < minimum
        or (strict and lo < torch.finfo(torch.float32).tiny)
    ):
        raise ValueError(f"Expected finite ordered range above {'or equal to ' if not strict else ''}{minimum}.")


def _query_key(query: ModelQuery) -> str:
    # Include the typed declaration and ordered targets, so identical inputs
    # share metadata while different properties or selector orders cannot alias.
    return f"randomization.{query!r}"


def _nominal(ctx: BuildContext, query: ModelQuery, shape: tuple[int, ...]) -> torch.Tensor:
    key = _query_key(query)
    if ctx.model is None:
        raise ValueError("Dynamics randomization requires a compiled scene model.")
    value = ctx.model.others[key]
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or not torch.isfinite(value).all():
        raise ValueError(f"Nominal model query {key!r} must be a finite tensor with shape {shape}.")
    return value.to(dtype=torch.float32).clone()


def _scaled_bounds(value: torch.Tensor, bounds: tuple[float, float], *, positive: bool = False) -> None:
    endpoints = torch.stack((value.double() * bounds[0], value.double() * bounds[1]))
    limit = torch.finfo(torch.float32)
    if not torch.isfinite(endpoints).all() or (endpoints.abs() > limit.max).any():
        raise ValueError("Randomization range produces values outside the float32 write range.")
    if positive and (endpoints < limit.tiny).any():
        raise ValueError("Randomization range must preserve positive normal float32 values.")


def randomize_parameter_scale(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    nominal: torch.Tensor,
    bounds: tuple[float, float],
) -> None:
    """One scale per target; vector components share a scale (e.g. force bounds)."""
    out = sim_writes["value"]
    shape = (env_ids.numel(), nominal.shape[0]) + (1,) * (nominal.ndim - 1)
    unit = ctx.rand.uniform(shape, dtype=out.dtype, device=out.device)
    out.copy_(nominal * (bounds[0] + (bounds[1] - bounds[0]) * unit))


def randomize_parameter_uniform(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    bounds: tuple[float, float],
) -> None:
    """Sample absolute non-negative joint parameters, including zero nominal values."""
    out = sim_writes["value"]
    out.copy_(bounds[0] + (bounds[1] - bounds[0]) * ctx.rand.uniform_like(out))


def randomize_contact_impedance(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    lower: torch.Tensor,
    upper: torch.Tensor,
) -> None:
    out = sim_writes["value"]
    out.copy_(lower + (upper - lower) * ctx.rand.uniform_like(out))


def randomize_link_inertia(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    second_moment: torch.Tensor,
    log_range: tuple[float, float],
    shear_range: tuple[float, float],
) -> None:
    out = sim_writes["value"]
    shape = (env_ids.numel(), second_moment.shape[0], 3)
    log_scale = ctx.rand.uniform(shape, dtype=out.dtype, device=out.device)
    shear = ctx.rand.uniform(shape, dtype=out.dtype, device=out.device)
    log_scale = log_range[0] + (log_range[1] - log_range[0]) * log_scale
    shear = shear_range[0] + (shear_range[1] - shear_range[0]) * shear
    out.copy_(randomize_inertia(second_moment, log_scale, shear))


@configclass(kw_only=True)
class JointArmatureRandomizationCfg(EventCfg):
    """Scale nominal armature, or sample absolute ``value_range`` when provided."""

    joints: tuple[str, ...] = ()
    scale_range: tuple[float, float] = (1.0, 1.0)
    value_range: tuple[float, float] | None = None

    mode: str = "reset"

    def model_queries(self) -> dict[str, ModelQuery]:
        if self.value_range is not None:
            return {}
        query = JointArmatureQuery(joints=self.joints)
        return {_query_key(query): query}

    def __call__(self, ctx: BuildContext) -> EventTerm:
        if self.value_range is not None:
            _range(self.value_range, minimum=0.0)
            return EventTerm(
                randomize_parameter_uniform,
                self.value_range,
                mode=self.mode,
                sim_writes={"value": JointArmatureWrite(self.joints)},
            )
        _range(self.scale_range, minimum=0.0)
        value = _nominal(ctx, JointArmatureQuery(joints=self.joints), (len(self.joints),))
        _scaled_bounds(value, self.scale_range)
        if (value < 0).any():
            raise ValueError("Nominal armature must be non-negative.")
        return EventTerm(
            randomize_parameter_scale,
            value,
            self.scale_range,
            mode=self.mode,
            sim_writes={"value": JointArmatureWrite(self.joints)},
        )


@configclass(kw_only=True)
class JointDampingRandomizationCfg(EventCfg):
    """Randomize passive damping, not actuator PD damping; absolute range takes precedence."""

    joints: tuple[str, ...] = ()
    scale_range: tuple[float, float] = (1.0, 1.0)
    value_range: tuple[float, float] | None = None

    mode: str = "reset"

    def model_queries(self) -> dict[str, ModelQuery]:
        if self.value_range is not None:
            return {}
        query = JointDampingQuery(joints=self.joints)
        return {_query_key(query): query}

    def __call__(self, ctx: BuildContext) -> EventTerm:
        if self.value_range is not None:
            _range(self.value_range, minimum=0.0)
            return EventTerm(
                randomize_parameter_uniform,
                self.value_range,
                mode=self.mode,
                sim_writes={"value": JointDampingWrite(self.joints)},
            )
        _range(self.scale_range, minimum=0.0)
        value = _nominal(ctx, JointDampingQuery(joints=self.joints), (len(self.joints),))
        _scaled_bounds(value, self.scale_range)
        if (value < 0).any():
            raise ValueError("Nominal joint damping must be non-negative.")
        return EventTerm(
            randomize_parameter_scale,
            value,
            self.scale_range,
            mode=self.mode,
            sim_writes={"value": JointDampingWrite(self.joints)},
        )


@configclass(kw_only=True)
class JointFrictionLossRandomizationCfg(EventCfg):
    """Scale nominal friction loss, or sample absolute ``value_range`` (including from zero)."""

    joints: tuple[str, ...] = ()
    scale_range: tuple[float, float] = (1.0, 1.0)
    value_range: tuple[float, float] | None = None

    mode: str = "reset"

    def model_queries(self) -> dict[str, ModelQuery]:
        if self.value_range is not None:
            return {}
        query = JointFrictionLossQuery(joints=self.joints)
        return {_query_key(query): query}

    def __call__(self, ctx: BuildContext) -> EventTerm:
        if self.value_range is not None:
            _range(self.value_range, minimum=0.0)
            return EventTerm(
                randomize_parameter_uniform,
                self.value_range,
                mode=self.mode,
                sim_writes={"value": JointFrictionLossWrite(self.joints)},
            )
        _range(self.scale_range, minimum=0.0)
        value = _nominal(ctx, JointFrictionLossQuery(joints=self.joints), (len(self.joints),))
        _scaled_bounds(value, self.scale_range)
        if (value < 0).any():
            raise ValueError("Nominal joint friction loss must be non-negative.")
        return EventTerm(
            randomize_parameter_scale,
            value,
            self.scale_range,
            mode=self.mode,
            sim_writes={"value": JointFrictionLossWrite(self.joints)},
        )


@configclass(kw_only=True)
class ActuatorForceRangeRandomizationCfg(EventCfg):
    """Scale finite nominal force bounds together, preserving ordering/asymmetry.

    Unlimited actuators need explicit finite bounds instead of scaling infinity.
    """

    actuators: tuple[str, ...] = ()
    scale_range: tuple[float, float] = (1.0, 1.0)

    mode: str = "reset"

    def model_queries(self) -> dict[str, ModelQuery]:
        query = ActuatorForceRangeQuery(actuators=self.actuators)
        return {_query_key(query): query}

    def __call__(self, ctx: BuildContext) -> EventTerm:
        _range(self.scale_range, minimum=0.0, strict=True)
        value = _nominal(ctx, ActuatorForceRangeQuery(actuators=self.actuators), (len(self.actuators), 2))
        _scaled_bounds(value, self.scale_range)
        if (value[:, 0] > value[:, 1]).any():
            raise ValueError("Nominal actuator force bounds must be ordered.")
        return EventTerm(
            randomize_parameter_scale,
            value,
            self.scale_range,
            mode=self.mode,
            sim_writes={"value": ActuatorForceRangeWrite(self.actuators)},
        )


@configclass(kw_only=True)
class GeomContactResponseRandomizationCfg(EventCfg):
    """Scale nominal [timeconst, dampratio] together for impedance contacts.

    This is not a stability guarantee: choose ranges appropriate for the physics
    timestep. Shared material slots share overrides; explicit contact pairs are
    unaffected. Non-representable direct-form spring getter sentinels are rejected.
    """

    geoms: tuple[str, ...] = ()
    scale_range: tuple[float, float] = (1.0, 1.0)

    mode: str = "reset"

    def model_queries(self) -> dict[str, ModelQuery]:
        query = GeomContactResponseQuery(geoms=self.geoms)
        return {_query_key(query): query}

    def __call__(self, ctx: BuildContext) -> EventTerm:
        _range(self.scale_range, minimum=0.0, strict=True)
        value = _nominal(ctx, GeomContactResponseQuery(geoms=self.geoms), (len(self.geoms), 2))
        if (value <= 0).any():
            raise ValueError("Nominal contact response must contain positive time constants and damping ratios.")
        _scaled_bounds(value, self.scale_range, positive=True)
        response = torch.stack((value.double() * self.scale_range[0], value.double() * self.scale_range[1]))
        frequency = 1 / (response[..., 0] * response[..., 1])
        spring = torch.stack((frequency, frequency.square(), 2 * frequency * response[..., 1]))
        limits = torch.finfo(torch.float32)
        if not torch.isfinite(spring).all() or (spring < limits.tiny).any() or (spring > limits.max).any():
            raise ValueError("Contact response range produces unrepresentable float32 spring coefficients.")
        return EventTerm(
            randomize_parameter_scale,
            value,
            self.scale_range,
            mode=self.mode,
            sim_writes={"value": GeomContactResponseWrite(self.geoms)},
        )


@configclass(kw_only=True)
class GeomContactImpedanceRandomizationCfg(EventCfg):
    """Sample valid [d0, dmax, width, middle, power] component ranges.

    Requires non-overlapping d0/dmax ranges to preserve d0 <= dmax. Configure
    impedance-based geoms with distinct material slots for independent sampling;
    shared slots are last-write-wins and explicit contact pairs are unaffected.
    """

    geoms: tuple[str, ...] = ()
    d0_range: tuple[float, float] = (0.9, 0.9)
    dmax_range: tuple[float, float] = (0.95, 0.95)
    width_range: tuple[float, float] = (0.001, 0.001)
    middle_range: tuple[float, float] = (0.5, 0.5)
    power_range: tuple[float, float] = (2.0, 2.0)

    mode: str = "reset"

    def __call__(self, ctx: BuildContext) -> EventTerm:
        _range(self.d0_range, minimum=0.0)
        _range(self.dmax_range, minimum=0.0, strict=True)
        _range(self.width_range, minimum=0.0, strict=True)
        _range(self.middle_range, minimum=0.0, strict=True)
        _range(self.power_range, minimum=1.0)
        if self.d0_range[1] > self.dmax_range[0] or self.dmax_range[1] > 1 or self.middle_range[1] >= 1:
            raise ValueError("Impedance ranges require d0 <= dmax <= 1 and 0 < middle < 1.")
        lower = torch.tensor(
            [self.d0_range[0], self.dmax_range[0], self.width_range[0], self.middle_range[0], self.power_range[0]]
        )
        upper = torch.tensor(
            [self.d0_range[1], self.dmax_range[1], self.width_range[1], self.middle_range[1], self.power_range[1]]
        )
        if lower[1:4].min() <= 0 or upper[3] >= 1:
            raise ValueError("Impedance ranges lose their strict bounds in float32.")
        return EventTerm(
            randomize_contact_impedance,
            lower,
            upper,
            mode=self.mode,
            sim_writes={"value": GeomContactImpedanceWrite(self.geoms)},
        )


@configclass(kw_only=True)
class LinkInertiaRandomizationCfg(EventCfg):
    """Perturb central second moments, not six independent inertia components.

    An invertible upper-triangular affine map transforms C = tr(I)/2 E - I,
    then I' = tr(C') E - C'. This preserves physical realizability (positive
    principal moments and their triangle inequalities). Mass and COM do not
    change. Ranges describe log-axis stretches and off-diagonal shears, not
    inertia entries. Zero ranges reproduce nominal inertia.
    """

    links: tuple[str, ...] = ()
    log_scale_range: tuple[float, float] = (0.0, 0.0)
    shear_range: tuple[float, float] = (0.0, 0.0)

    mode: str = "reset"

    def model_queries(self) -> dict[str, ModelQuery]:
        query = LinkInertiaQuery(links=self.links)
        return {_query_key(query): query}

    def __call__(self, ctx: BuildContext) -> EventTerm:
        for bounds in (self.log_scale_range, self.shear_range):
            if not all(math.isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
                raise ValueError("Inertia perturbation ranges must be finite and ordered.")
        value = _nominal(ctx, LinkInertiaQuery(links=self.links), (len(self.links), 6))
        second_moment = prepare_inertia_randomization(value)
        validate_inertia_randomization_ranges(second_moment, self.log_scale_range, self.shear_range)
        return EventTerm(
            randomize_link_inertia,
            second_moment,
            self.log_scale_range,
            self.shear_range,
            mode=self.mode,
            sim_writes={"value": LinkInertiaWrite(self.links)},
        )
