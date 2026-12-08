# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Torch events dispatched on intervals, control steps, or simulator resets."""

from __future__ import annotations

import abc
import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, get_type_hints

import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.functional import bind_functional_params
from motrix_env_core.manager.sim_reset import ResetTerm
from motrix_env_core.manager.terms import canonicalize_term_args, canonicalize_term_kwargs
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.model import ModelQuery
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.write import SimWrite, WriteProgram

EventMode = Literal["interval", "step", "reset"]


@configclass(kw_only=True)
class EventCfg(abc.ABC):
    """Construct an interval, step, or reset event.

    ``mode="interval"`` samples independently per-lane delays in
    ``interval_range_s``; ``mode="step"`` fires every control step for all
    environments. ``mode="reset"`` fires for selected rows on every simulator
    reset, including initialization, episode resets, and simulator-only resets.
    Step and reset modes do not use ``interval_range_s``.

    Step-event writes must not overlap action-owned actuator ctrl routes:
    the merged pre-physics write program rejects duplicate routes at compile
    time. Unowned actuator routes can be written by step events.
    """

    # OmegaConf structured configs do not support Literal annotations.
    mode: str = "interval"
    interval_range_s: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("interval", "step", "reset"):
            raise ValueError(f"Event mode must be 'interval', 'step', or 'reset', got {self.mode!r}.")
        if self.mode == "interval":
            if self.interval_range_s is None:
                raise ValueError("Event interval_range_s is required when mode is 'interval'.")
            if len(self.interval_range_s) != 2:
                raise ValueError("Event interval_range_s must contain two finite positive bounds.")
            low, high = self.interval_range_s
            if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
                raise ValueError("Event interval_range_s must satisfy 0 < low <= high with finite bounds.")

    def model_queries(self) -> dict[str, ModelQuery]:
        """Declare static model inputs needed before constructing this event."""
        return {}

    @abc.abstractmethod
    def __call__(self, ctx: BuildContext) -> EventTerm:
        """Construct an independently owned descriptor without retaining an environment."""
        raise NotImplementedError


@configclass(kw_only=True)
class FuncEventCfg(EventCfg):
    """Declare ``func(ctx, env_ids, sim_writes, **params)`` for any event mode.

    Static parameters, including omitted defaults, are bound at build time.
    Simulator writes and scheduling follow the same contract as custom EventCfgs.
    Read simulator tensors through ``ctx.sim``; event params do not bind data queries.
    """

    func: Callable[..., None]
    sim_writes: dict[str, SimWrite]
    params: dict[str, Any] = field(default_factory=dict)

    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            self.func,
            sim_writes=self.sim_writes,
            mode=self.mode,
            kwargs=bind_functional_params(self.func, self.params, runtime_parameters=3),
        )


@configclass
class ManagerEventsCfg:
    """Typed declaration group for interval, step, and reset events."""

    def to_dict(self) -> dict[str, EventCfg]:
        return manager_group_to_dict(self, ManagerEventsCfg, EventCfg, label="event")


@dataclass(slots=True, init=False)
class EventTerm:
    """Event dispatch and explicit simulator dependencies.

    Dispatch is ``(ctx: ManagerContext, env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor], *static)``. Interval outputs are
    separate compact K-row scratch tensors aligned with ``env_ids``; step
    outputs are the merged program's full-batch buffers (K=N). Fully populate
    each output in place without changing the mapping structure. Interval
    dispatch runs eagerly; step dispatch joins the compiled pre-physics kernel.
    Reset outputs are compact K-row views aligned with the original ``env_ids``;
    ``ctx`` remains full-batch. Reset events run after command reset hooks in
    the same compiled reset kernel and write program, in declaration order.
    Their routes must not overlap other reset writes. All dispatches read the
    existing ``ctx.sim`` snapshot, not intermediate simulator write outputs.
    """

    dispatch: Callable[..., None]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    sim_writes: dict[str, SimWrite]
    mode: EventMode

    def __init__(
        self,
        dispatch: Callable[..., None],
        *args: Any,
        sim_writes: dict[str, SimWrite],
        mode: EventMode = "interval",
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        if not inspect.isfunction(dispatch):
            raise TypeError(f"Event dispatch must be a Python function, got {type(dispatch).__name__}.")
        if mode not in ("interval", "step", "reset"):
            raise ValueError(f"Event mode must be 'interval', 'step', or 'reset', got {mode!r}.")
        self.dispatch = dispatch
        self.args = args
        self.kwargs = {} if kwargs is None else dict(kwargs)
        self.sim_writes = dict(sim_writes)
        self.mode = mode


def _validate_dispatch(name: str, term: EventTerm) -> None:
    parameters = tuple(inspect.signature(term.dispatch).parameters.values())
    positional_count = 3 + len(term.args)
    if (
        len(parameters) != positional_count + len(term.kwargs)
        or any(
            parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for parameter in parameters[:positional_count]
        )
        or set(parameter.name for parameter in parameters[positional_count:]) != term.kwargs.keys()
        or any(
            parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            for parameter in parameters[positional_count:]
        )
    ):
        raise TypeError(
            f"Manager event {name!r} dispatch must take ctx, env_ids, sim_writes "
            f"and {len(term.args)} static positional arguments plus keyword parameters {tuple(term.kwargs)}."
        )
    annotations = get_type_hints(term.dispatch, include_extras=True)
    expected = (ManagerContext, torch.Tensor, Mapping[str, torch.Tensor])
    if any(annotations.get(parameter.name) != annotation for parameter, annotation in zip(parameters, expected)):
        raise TypeError(
            f"Manager event {name!r} dispatch must annotate its first three parameters as ManagerContext, "
            "torch.Tensor, and Mapping[str, torch.Tensor]."
        )


@dataclass
class _IntervalEvent:
    term: EventTerm
    interval_range_s: tuple[float, float]
    write_program: WriteProgram
    buffers: dict[str, torch.Tensor]
    scratch: dict[str, torch.Tensor]
    deadlines: torch.Tensor
    earliest: float = math.inf

    def reschedule(self, env_ids: torch.Tensor, elapsed: float) -> None:
        low, high = self.interval_range_s
        # Use the default Torch RNG, shared with numerical terms and seeded by
        # the training entry point. Explicit device follows the backend, not a default.
        delays = torch.rand(env_ids.numel(), device=self.deadlines.device, dtype=self.deadlines.dtype)
        self.deadlines[env_ids] = delays * (high - low) + low + elapsed
        self.earliest = self.deadlines.min().item()

    def apply(self, ctx: ManagerContext, elapsed: float) -> None:
        # Repeated control-dt additions can land just below an exact deadline.
        # Use the same roundoff allowance for the scalar gate and row selection.
        cutoff = elapsed + max(1.0, abs(elapsed)) * 1e-12
        if cutoff < self.earliest:
            return
        env_ids = torch.nonzero(self.deadlines <= cutoff, as_tuple=True)[0]
        compact = {key: scratch[: env_ids.numel()] for key, scratch in self.scratch.items()}
        self.term.dispatch(ctx, env_ids, compact, *self.term.args, **self.term.kwargs)
        for key, buffer in self.buffers.items():
            buffer[env_ids] = compact[key]
        self.write_program.execute(env_ids)
        self.reschedule(env_ids, elapsed)


@dataclass
class _StepEvent:
    name: str
    term: EventTerm


class EventManager:
    """Own per-event programs and prephysics interval clocks.

    The caller supplies its live context to each interval application; the
    manager does not retain it. Reset episode rows (including initialization)
    to start their timers. Simulator-only resets must not call
    :meth:`reset`. A due lane fires at most once per apply call, resampling from
    the current clock rather than replaying missed intervals after a large dt.
    Events run in declaration order. ``ctx.sim`` remains the normal task
    snapshot; event execution does not refresh simulator reads.

    ``mode="step"`` events hold no per-lane clock: the environment merges all
    their write declarations with the action ctrl writes into one pre-physics
    write program and passes its full-batch buffers explicitly to
    :meth:`apply_step` on every control step for all environments before the
    single merged write execution. ``mode="reset"`` events also hold no clock;
    :meth:`reset_terms` lowers them into the environment's shared reset program.
    The :meth:`reset` method only resamples interval clocks, not reset events.
    """

    def __init__(self, cfgs: dict[str, EventCfg], build_context: BuildContext, sim: SimBackend) -> None:
        self.terms: dict[str, EventTerm] = {}
        self._events: list[_IntervalEvent] = []
        self._step_events: list[_StepEvent] = []
        self._elapsed = 0.0
        for name, cfg in cfgs.items():
            if not isinstance(cfg, EventCfg):
                raise TypeError(f"Manager event {name!r} must be an EventCfg, got {type(cfg).__name__}.")
            # Configs are mutable; validate at the construction boundary too.
            EventCfg.__post_init__(cfg)
            created = cfg(build_context)
            if not isinstance(created, EventTerm):
                raise TypeError(f"Manager event {name!r} __call__() must return EventTerm.")
            args = canonicalize_term_args(created.args, context=f"Manager event {name!r}")
            term = EventTerm(
                created.dispatch,
                *args,
                sim_writes=created.sim_writes,
                mode=cfg.mode,
                kwargs=canonicalize_term_kwargs(created.kwargs, context=f"Manager event {name!r}"),
            )
            _validate_dispatch(name, term)
            if any(isinstance(value, SimDataQuery) for value in (*term.args, *term.kwargs.values())):
                raise TypeError(
                    f"Manager event {name!r} does not bind data query arguments; read tensors through ctx.sim."
                )
            if not term.sim_writes:
                raise ValueError(f"Manager event {name!r} must declare at least one simulator write.")
            for key, write in term.sim_writes.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("Manager event write names must be non-empty strings.")
                if not isinstance(write, SimWrite):
                    raise TypeError(f"Manager event {name!r} write {key!r} must be a SimWrite.")
            self.terms[name] = term
            if term.mode == "reset":
                continue
            if term.mode == "step":
                self._step_events.append(_StepEvent(name=name, term=term))
                continue
            write_program = sim.compile_writes(term.sim_writes, reset=False)
            buffers = {key: write_program.buffer(key) for key in term.sim_writes}
            deadlines = torch.full(
                (build_context.num_envs,), math.inf, dtype=torch.float64, device=next(iter(buffers.values())).device
            )
            self._events.append(
                _IntervalEvent(
                    term=term,
                    interval_range_s=tuple(cfg.interval_range_s),
                    write_program=write_program,
                    buffers=buffers,
                    scratch={key: torch.empty_like(buffer) for key, buffer in buffers.items()},
                    deadlines=deadlines,
                )
            )

    def reset_terms(self) -> dict[str, ResetTerm]:
        """Lower reset events into the shared simulator-reset schedule."""
        return {
            name: ResetTerm(term.dispatch, *term.args, writes=term.sim_writes, kwargs=term.kwargs)
            for name, term in self.terms.items()
            if term.mode == "reset"
        }

    def step_write_declarations(self) -> dict[str, dict[str, SimWrite]]:
        """Return step-event write declarations keyed by event, in declaration order."""
        return {event.name: dict(event.term.sim_writes) for event in self._step_events}

    def apply_step(self, ctx: ManagerContext, buffers: Mapping[str, Mapping[str, torch.Tensor]]) -> None:
        """Fire every step event for the full batch into the supplied merged buffers."""
        for event in self._step_events:
            event.term.dispatch(ctx, ctx.env_id, buffers[event.name], *event.term.args, **event.term.kwargs)

    def reset(self, env_ids: torch.Tensor) -> None:
        """Resample only episode-reset rows without firing or changing other clocks."""
        if env_ids.numel() == 0:
            return
        for event in self._events:
            event.reschedule(env_ids, self._elapsed)

    def apply_interval(self, ctx: ManagerContext, dt: float) -> None:
        """Advance the control clock and apply due interval events before physics.

        The no-due path performs only Python scalar operations per event: no
        tensor scan, deadline decrement, query execution, or device-to-host sync.
        Full-batch selection and earliest-deadline reduction occur only on a
        due event (or episode reset).
        """
        self._elapsed += dt
        for event in self._events:
            event.apply(ctx, self._elapsed)


__all__ = ["EventCfg", "EventManager", "EventMode", "EventTerm", "FuncEventCfg", "ManagerEventsCfg"]
