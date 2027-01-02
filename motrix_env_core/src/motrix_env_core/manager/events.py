# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Torch events dispatched at startup, intervals, control steps, or episode and simulator resets."""

from __future__ import annotations

import abc
import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_args, get_type_hints

import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.context import BuildContext, ManagerContext, is_context_annotation
from motrix_env_core.manager.functional import bind_functional_params
from motrix_env_core.manager.kernel_data import validate_kernel_data
from motrix_env_core.manager.parameter_tree import iter_parameter_leaves, parameter_path
from motrix_env_core.manager.reset import SimResetTerm
from motrix_env_core.manager.terms import canonicalize_term_args, canonicalize_term_kwargs
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.write import CtrlTargetsWrite, SimWrite, WriteProgram

if TYPE_CHECKING:
    from motrix_env_core.manager.resolver import TermCall

EventMode = Literal["interval", "step", "post_physics", "episode_reset", "sim_reset", "startup"]
EventResetMode = Literal["episode_reset", "sim_reset"]


def _validate_mode(mode: EventMode) -> None:
    if mode == "reset":
        raise ValueError("Event mode 'reset' was renamed to 'sim_reset'; use 'episode_reset' for episode-only updates.")
    if mode not in get_args(EventMode):
        raise ValueError(f"Event mode must be one of {get_args(EventMode)}, got {mode!r}.")


@configclass(kw_only=True)
class EventCfg(abc.ABC):
    """Construct a scheduled event.

    ``mode="interval"`` samples independently per-lane delays in
    ``interval_range_s``; ``mode="step"`` fires before physics for all rows.
    ``mode="post_physics"`` updates task state once per control step for all
    rows after simulator reads refresh and before command updates. It does not
    run during initialization, explicit resets or observation publication.
    ``mode="episode_reset"`` updates task state at initialization
    and explicit or automatic episode resets, before managers reset. It sees
    the completed episode lengths and must not declare simulator writes.
    ``mode="sim_reset"`` fires after command resets for all of those rows
    plus any simulator-only reset rows.
    ``mode="startup"`` runs once for the full batch before the first reset.
    Only interval mode uses ``interval_range_s``. Manager resets restore DOF state
    and actuator controls but preserve physical parameter overrides and mocap
    poses unless simulator reset events explicitly overwrite them.

    ``post_physics`` and ``episode_reset`` cannot declare simulator writes.
    Actuator control requests belong exclusively to ActionTerm.
    """

    mode: EventMode = "interval"
    interval_range_s: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _validate_mode(self.mode)
        if self.mode == "interval":
            if self.interval_range_s is None:
                raise ValueError("Event interval_range_s is required when mode is 'interval'.")
            if len(self.interval_range_s) != 2:
                raise ValueError("Event interval_range_s must contain two finite positive bounds.")
            low, high = self.interval_range_s
            if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
                raise ValueError("Event interval_range_s must satisfy 0 < low <= high with finite bounds.")

    @abc.abstractmethod
    def __call__(self, ctx: BuildContext) -> EventTerm:
        """Construct an independently owned descriptor without retaining an environment."""
        raise NotImplementedError


@configclass(kw_only=True)
class FuncEventCfg(EventCfg):
    """Declare ``func(ctx, env_ids, **params)`` for any event mode.

    Static parameters, including omitted defaults, are bound at build time.
    Simulator writes and scheduling follow the same contract as custom EventCfgs.
    Declare reads and writes as query- and SimWrite-valued params, including
    nested mappings; the resolver binds their leaves to runtime tensors.
    """

    func: Callable[..., None]
    params: dict[str, Any] = field(default_factory=dict)

    def __call__(self, ctx: BuildContext) -> EventTerm:
        params = bind_functional_params(self.func, self.params, runtime_parameters=2)
        return EventTerm(self.func, mode=self.mode, kwargs=params)


@configclass
class ManagerEventsCfg:
    """Typed declaration group for scheduled events."""

    def to_dict(self) -> dict[str, EventCfg]:
        return manager_group_to_dict(self, ManagerEventsCfg, EventCfg, label="event")


@dataclass(frozen=True)
class EventRuntime(abc.ABC):
    """Private step-event kernel data. Allocate tensors in EventCfg and mutate them in place."""

    @abc.abstractmethod
    def update(self, ctx: ManagerContext, env_ids: torch.Tensor, *args: Any, **kwargs: Any) -> None:
        """Advance all rows before physics with the event's declared inputs and outputs."""

    @abc.abstractmethod
    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        """Reset only the selected original rows, including all rows at initialization."""


@dataclass(slots=True, init=False)
class EventTerm:
    """Event dispatch and explicit simulator dependencies.

    Dispatch is ``(ctx: ManagerContext, env_ids: torch.Tensor, *args, **kwargs)``.
    Simulator reads and writes are declared in the parameter tree and bound to
    tensors before dispatch. Startup dispatch runs eagerly with full-batch
    outputs before the first reset. Interval outputs are
    separate compact K-row scratch tensors aligned with ``env_ids``; step
    outputs are the merged program's full-batch buffers (K=N). Fully populate
    each output in place without changing the mapping structure. Interval
    dispatch runs eagerly; step dispatch joins the compiled pre-physics kernel.
    Post-physics events run in declaration order at the start of the compiled
    evaluate kernel with the full ``ctx.env_id`` and refreshed input snapshot.
    Episode reset events share a compiled schedule with metric reduction on
    episode rows, before the other managers reset.
    Simulator reset outputs are compact K-row views aligned with the original ``env_ids``;
    ``ctx`` remains full-batch. Simulator reset events run after command reset hooks in
    the same compiled reset kernel and write program, in declaration order.
    Their routes must not overlap other reset writes. All dispatches read the
    explicit simulator read snapshot, not intermediate simulator write outputs.
    ``args`` and ``kwargs`` retain the complete parameter declarations, including
    nested mappings of simulator reads, writes, and model inputs.
    """

    dispatch: Callable[..., None] | EventRuntime
    reset_mode: EventResetMode | None
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    mode: EventMode

    def __init__(
        self,
        dispatch: Callable[..., None] | EventRuntime,
        *args: Any,
        mode: EventMode = "interval",
        reset_mode: EventResetMode | None = None,
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        if isinstance(dispatch, EventRuntime):
            if mode != "step":
                raise ValueError("EventRuntime requires mode='step'.")
            if reset_mode not in get_args(EventResetMode):
                raise ValueError("EventRuntime requires reset_mode='episode_reset' or 'sim_reset'.")
        elif not inspect.isfunction(dispatch):
            raise TypeError(f"Event dispatch must be a Python function or EventRuntime, got {type(dispatch).__name__}.")
        elif reset_mode is not None:
            raise ValueError("Only EventRuntime accepts reset_mode.")
        _validate_mode(mode)
        self.dispatch = dispatch
        self.reset_mode = reset_mode
        self.args = args
        self.kwargs = {} if kwargs is None else dict(kwargs)
        self.mode = mode

    @property
    def function(self) -> Callable[..., None]:
        return self.dispatch.update if isinstance(self.dispatch, EventRuntime) else self.dispatch

    def write_declarations(self) -> dict[str, SimWrite]:
        """Collect simulator writes by their paths in the complete parameter tree."""
        arguments = tuple((f"args[{index}]", arg) for index, arg in enumerate(self.args)) + (("params", self.kwargs),)
        return {
            path: value
            for argument_path, argument in arguments
            for path, value in iter_parameter_leaves(argument, path=argument_path)
            if isinstance(value, SimWrite)
        }


def _validate_dispatch(name: str, function: Callable[..., None], args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    parameters = tuple(inspect.signature(function).parameters.values())
    runtime_parameters = 2
    positional_count = runtime_parameters + len(args)
    if (
        len(parameters) != positional_count + len(kwargs)
        or any(
            parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for parameter in parameters[:positional_count]
        )
        or set(parameter.name for parameter in parameters[positional_count:]) != kwargs.keys()
        or any(
            parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            for parameter in parameters[positional_count:]
        )
    ):
        raise TypeError(
            f"Manager event {name!r} dispatch must take {runtime_parameters} runtime parameters "
            f"and {len(args)} static positional arguments plus keyword parameters {tuple(kwargs)}."
        )
    annotations = get_type_hints(function, include_extras=True)
    expected = (ManagerContext, torch.Tensor)
    if (
        not is_context_annotation(annotations.get(parameters[0].name))
        or annotations.get(parameters[1].name) is not torch.Tensor
    ):
        raise TypeError(
            f"Manager event {name!r} dispatch must annotate its first {runtime_parameters} parameters as {expected}."
        )


def _reset_event(ctx: ManagerContext, env_ids: torch.Tensor, runtime: EventRuntime) -> None:
    runtime.reset(ctx, env_ids)


@dataclass
class _IntervalEvent:
    call: TermCall
    interval_range_s: tuple[float, float]
    write_program: WriteProgram | None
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

    def apply(
        self,
        ctx: ManagerContext,
        elapsed: float,
        sim_states: Mapping[str, torch.Tensor] | None,
    ) -> None:
        # Repeated control-dt additions can land just below an exact deadline.
        # Use the same roundoff allowance for the scalar gate and row selection.
        cutoff = elapsed + max(1.0, abs(elapsed)) * 1e-12
        if cutoff < self.earliest:
            return
        env_ids = torch.nonzero(self.deadlines <= cutoff, as_tuple=True)[0]
        compact = {key: scratch[: env_ids.numel()] for key, scratch in self.scratch.items()}
        self.call.invoke(ctx, env_ids, sim_states=sim_states, sim_writes=compact)
        for key, buffer in self.buffers.items():
            buffer[env_ids] = compact[key]
        if self.write_program is not None:
            self.write_program.execute(env_ids)
        self.reschedule(env_ids, elapsed)


class EventManager:
    """Own per-event programs and prephysics interval clocks.

    The caller supplies its live context to each interval application; the
    manager does not retain it. Reset episode rows (including initialization)
    to start their timers. Simulator-only resets must not call
    :meth:`reset`. A due lane fires at most once per apply call, resampling from
    the current clock rather than replaying missed intervals after a large dt.
    Events run in declaration order. Explicit simulator inputs remain the normal task
    snapshot; event execution does not refresh simulator reads. All modes may
    update task state without declaring simulator writes; state-only interval
    events retain normal per-lane scheduling without a backend write program.

    ``mode="step"`` events hold no per-lane clock: the environment merges all
    their write declarations with the action ctrl writes into one pre-physics
    write program and binds its full-batch output buffers once through
    :meth:`bind_step_buffers`. :meth:`apply_step` fills those borrowed buffers
    for all environments before the single merged write execution. ``mode="sim_reset"`` events also hold no clock;
    :meth:`sim_reset_terms` lowers them into the environment's shared reset program.
    The :meth:`reset` method only resamples interval clocks, not reset events.
    """

    def __init__(
        self,
        cfgs: dict[str, EventCfg],
        build_context: BuildContext,
    ) -> None:
        self.terms: dict[str, EventTerm] = {}
        self._write_declarations: dict[str, dict[str, SimWrite]] = {}
        self._interval_events: dict[str, _IntervalEvent] = {}
        self._startup_calls: list[tuple[TermCall, WriteProgram | None, dict[str, torch.Tensor]]] = []
        self.episode_reset_calls: list[TermCall] = []
        self.post_physics_calls: list[TermCall] = []
        self._step_calls: dict[str, TermCall] = {}
        self._step_buffers: dict[str, Mapping[str, torch.Tensor]] = {}
        self._interval_ranges: dict[str, tuple[float, float]] = {}
        self._num_envs = build_context.num_envs
        self._elapsed = 0.0
        for name, cfg in cfgs.items():
            if not isinstance(cfg, EventCfg):
                raise TypeError(f"Manager event {name!r} must be an EventCfg, got {type(cfg).__name__}.")
            # Configs are mutable; validate at the construction boundary too.
            EventCfg.__post_init__(cfg)
            created = cfg(build_context)
            if not isinstance(created, EventTerm):
                raise TypeError(f"Manager event {name!r} __call__() must return EventTerm.")
            args = canonicalize_term_args(created.args, context=f"Manager event {name!r}", allow_sim_writes=True)
            term = EventTerm(
                created.dispatch,
                *args,
                mode=cfg.mode,
                reset_mode=created.reset_mode,
                kwargs=canonicalize_term_kwargs(
                    created.kwargs, context=f"Manager event {name!r}", allow_sim_writes=True
                ),
            )
            _validate_dispatch(name, term.function, term.args, term.kwargs)
            if isinstance(term.dispatch, EventRuntime):
                validate_kernel_data(term.dispatch, context=f"Manager event {name!r}")
                _validate_dispatch(f"{name}.reset", term.dispatch.reset, (), {})
            writes = term.write_declarations()
            if term.mode in ("episode_reset", "post_physics") and writes:
                raise ValueError(f"Manager event {name!r}: {term.mode} cannot declare simulator writes.")
            if any(isinstance(write, CtrlTargetsWrite) for write in writes.values()):
                raise ValueError(f"Manager event {name!r} must not write actuator controls; use an ActionTerm.")
            self.terms[name] = term
            self._write_declarations[name] = writes
            if term.mode == "interval":
                self._interval_ranges[name] = tuple(cfg.interval_range_s)
            elif term.mode == "step" and not writes:
                self._step_buffers[name] = {}

    def bind_calls(
        self,
        query_keys: Mapping[SimDataQuery, str],
        sim_model_params: Mapping[SimModelDeclaration, Any],
        *,
        sim: SimBackend,
    ) -> None:
        """Bind event inputs and compile independent startup and interval writes."""
        from motrix_env_core.manager.resolver import ManagerTermResolver, TermCall

        resolver = ManagerTermResolver(query_keys, sim_model_params=sim_model_params)
        for name, term in self.terms.items():
            parameters = tuple(inspect.signature(term.function).parameters.values())
            annotations = get_type_hints(term.function, include_extras=True)
            runtime_parameters = 2
            arguments = tuple(
                zip((parameter.name for parameter in parameters[runtime_parameters:]), term.args)
            ) + tuple(term.kwargs.items())
            for parameter_name, value in arguments:
                resolver.validate_input_annotation(
                    value, annotations.get(parameter_name), context=f"event.{name}.{parameter_name}"
                )

        for name, term in self.terms.items():
            if term.mode == "sim_reset":
                # The reset program resolver binds simulator reset calls.
                continue
            call = TermCall(
                term.function,
                tuple(resolver._resolve_term_arg(arg, path=f"args[{index}]") for index, arg in enumerate(term.args)),
                kwargs={
                    key: resolver._resolve_term_arg(arg, path=parameter_path("params", key))
                    for key, arg in term.kwargs.items()
                },
            )
            if term.mode == "step":
                self._step_calls[name] = call
                if isinstance(term.dispatch, EventRuntime) and term.reset_mode == "episode_reset":
                    self.episode_reset_calls.append(TermCall(term.dispatch.reset, ()))
                continue
            if term.mode == "post_physics":
                self.post_physics_calls.append(call)
                continue
            if term.mode == "episode_reset":
                self.episode_reset_calls.append(call)
                continue
            writes = self._write_declarations[name]
            write_program = sim.compile_writes(writes, reset=False) if writes else None
            buffers = {key: write_program.buffer(key) for key in writes} if write_program is not None else {}
            if term.mode == "startup":
                self._startup_calls.append((call, write_program, buffers))
                continue
            # Write-backed clocks follow backend storage; state-only clocks use
            # the assembly default device, like task-owned command tensors.
            deadlines = torch.full(
                (self._num_envs,),
                math.inf,
                dtype=torch.float64,
                device=next(iter(buffers.values())).device if buffers else None,
            )
            self._interval_events[name] = _IntervalEvent(
                call=call,
                interval_range_s=self._interval_ranges.pop(name),
                write_program=write_program,
                buffers=buffers,
                scratch={key: torch.empty_like(buffer) for key, buffer in buffers.items()},
                deadlines=deadlines,
            )

    def apply_startup(self, ctx: ManagerContext, *, sim_states: Mapping[str, torch.Tensor]) -> bool:
        """Consume startup calls in declaration order and report whether reads need refreshing."""
        wrote = False
        for call, program, outputs in self._startup_calls:
            call.invoke(ctx, ctx.env_id, sim_states=sim_states, sim_writes=outputs)
            if program is not None:
                program.execute()
                wrote = True
        self._startup_calls.clear()
        return wrote

    def sim_reset_terms(self) -> dict[str, SimResetTerm]:
        """Lower sim_reset events into the shared simulator-reset schedule."""
        terms = {}
        for name, term in self.terms.items():
            if term.mode == "sim_reset":
                terms[name] = SimResetTerm(
                    term.function, *term.args, writes=self._write_declarations[name], kwargs=term.kwargs
                )
            elif term.reset_mode == "sim_reset":
                terms[name] = SimResetTerm(_reset_event, term.dispatch, writes={})
        return terms

    def step_write_declarations(self) -> dict[str, dict[str, SimWrite]]:
        """Return step-event write declarations keyed by event, in declaration order."""
        return {name: dict(self._write_declarations[name]) for name, term in self.terms.items() if term.mode == "step"}

    def bind_step_buffers(self, buffers: Mapping[str, Mapping[str, torch.Tensor]]) -> None:
        """Borrow the outputs compiled into the environment's merged write program."""
        self._step_buffers.update(buffers)

    def apply_step(
        self,
        ctx: ManagerContext,
        *,
        sim_states: Mapping[str, torch.Tensor] | None = None,
    ) -> None:
        """Fire every step event for the full batch into its bound output buffers."""
        for name, call in self._step_calls.items():
            call.invoke(ctx, ctx.env_id, sim_states=sim_states, sim_writes=self._step_buffers[name])

    def reset(self, env_ids: torch.Tensor) -> None:
        """Resample only episode-reset rows without firing or changing other clocks."""
        if env_ids.numel() == 0:
            return
        for event in self._interval_events.values():
            event.reschedule(env_ids, self._elapsed)

    def apply_interval(
        self, ctx: ManagerContext, dt: float, *, sim_states: Mapping[str, torch.Tensor] | None = None
    ) -> None:
        """Advance the control clock and apply due interval events before physics.

        The no-due path performs only Python scalar operations per event: no
        tensor scan, deadline decrement, query execution, or device-to-host sync.
        Full-batch selection and earliest-deadline reduction occur only on a
        due event (or episode reset).
        """
        self._elapsed += dt
        for event in self._interval_events.values():
            event.apply(ctx, self._elapsed, sim_states)


__all__ = [
    "EventCfg",
    "EventManager",
    "EventMode",
    "EventResetMode",
    "EventRuntime",
    "EventTerm",
    "FuncEventCfg",
    "ManagerEventsCfg",
]
