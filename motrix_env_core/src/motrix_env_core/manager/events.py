# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Torch interval events applied before physics, independently of episode terms."""

from __future__ import annotations

import abc
import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, get_type_hints

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.terms import BaseTerm, canonicalize_term_args
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.read import PhysicsReadProgram, SimDataQuery
from motrix_env_core.sim.write import SimWrite, WriteProgram


@configclass(kw_only=True)
class EventCfg(abc.ABC):
    """Construct an interval event with independently sampled per-lane delays."""

    interval_range_s: tuple[float, float]

    def __post_init__(self) -> None:
        if len(self.interval_range_s) != 2:
            raise ValueError("Event interval_range_s must contain two finite positive bounds.")
        low, high = self.interval_range_s
        if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
            raise ValueError("Event interval_range_s must satisfy 0 < low <= high with finite bounds.")

    @abc.abstractmethod
    def __call__(self, ctx: BuildContext) -> EventTerm:
        """Construct an independently owned descriptor without retaining an environment."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True, init=False)
class EventTerm(BaseTerm):
    """Event dispatch and explicit simulator dependencies.

    Dispatch is ``(ctx: ManagerContext, env_ids: torch.Tensor,
    sim_reads: Mapping[str, torch.Tensor], sim_writes: Mapping[str, torch.Tensor],
    *static)``. ``ctx`` and each read retain the full N-row layout: gather reads
    with the original ``env_ids``. Only selected read rows are refreshed, so
    other rows must not be consumed. Outputs are separate compact K-row scratch
    tensors aligned with ``env_ids``; fully populate each output in place.
    Neither mapping's structure may be changed. Numerical dispatch runs eagerly;
    changing K and infrequent small events do not justify compilation by default.
    """

    reads: dict[str, SimDataQuery]
    writes: dict[str, SimWrite]

    def __init__(
        self,
        dispatch: Callable[..., None],
        *args: Any,
        reads: dict[str, SimDataQuery],
        writes: dict[str, SimWrite],
    ) -> None:
        # BaseTerm descriptors are immutable; copy declarations into owned maps.
        object.__setattr__(self, "reads", dict(reads))
        object.__setattr__(self, "writes", dict(writes))
        BaseTerm.__init__(self, dispatch, *args)


def _validate_dispatch(name: str, term: EventTerm) -> None:
    parameters = tuple(inspect.signature(term.dispatch).parameters.values())
    if len(parameters) != 4 + len(term.args) or any(
        parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for parameter in parameters
    ):
        raise TypeError(
            f"Manager event {name!r} dispatch must take ctx, env_ids, sim_reads, sim_writes "
            f"and {len(term.args)} static positional arguments."
        )
    annotations = get_type_hints(term.dispatch, include_extras=True)
    expected = (ManagerContext, torch.Tensor, Mapping[str, torch.Tensor], Mapping[str, torch.Tensor])
    if any(annotations.get(parameter.name) != annotation for parameter, annotation in zip(parameters, expected)):
        raise TypeError(
            f"Manager event {name!r} dispatch must annotate its first four parameters as ManagerContext, "
            "torch.Tensor, Mapping[str, torch.Tensor], and Mapping[str, torch.Tensor]."
        )


@dataclass
class _IntervalEvent:
    term: EventTerm
    interval_range_s: tuple[float, float]
    read_program: PhysicsReadProgram
    write_program: WriteProgram
    reads: dict[str, torch.Tensor]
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


class EventManager:
    """Own per-event programs and prephysics interval clocks.

    Bind the resolver's full context once, then reset episode rows (including
    initialization) to start their timers. Simulator-only resets must not call
    :meth:`reset`. A due lane fires at most once per apply call, resampling from
    the current clock rather than replaying missed intervals after a large dt.
    Events run in declaration order; each due event rereads simulator state
    after preceding writes. ``ctx.sim`` is the normal task snapshot, not an
    event-refreshed read mapping: use explicit ``sim_reads`` for fresh physics.
    """

    def __init__(self, cfgs: dict[str, EventCfg], build_context: BuildContext, sim: SimBackend) -> None:
        self.terms: dict[str, EventTerm] = {}
        self._events: list[_IntervalEvent] = []
        self._context: ManagerContext | None = None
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
            if any(isinstance(arg, SimDataQuery) for arg in args):
                raise TypeError(f"Manager event {name!r} must declare simulator queries in reads, not static args.")
            term = EventTerm(created.dispatch, *args, reads=created.reads, writes=created.writes)
            _validate_dispatch(name, term)
            if not term.writes:
                raise ValueError(f"Manager event {name!r} must declare at least one simulator write.")
            for key, query in term.reads.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("Manager event read names must be non-empty strings.")
                if not isinstance(query, SimDataQuery):
                    raise TypeError(f"Manager event {name!r} read {key!r} must be a SimDataQuery.")
            for key, write in term.writes.items():
                if not isinstance(key, str) or not key:
                    raise ValueError("Manager event write names must be non-empty strings.")
                if not isinstance(write, SimWrite):
                    raise TypeError(f"Manager event {name!r} write {key!r} must be a SimWrite.")
            read_program = sim.compile_reads(term.reads)
            write_program = sim.compile_writes(term.writes, reset=False)
            buffers = {key: write_program.buffer(key) for key in term.writes}
            device = next(iter(buffers.values())).device
            deadlines = torch.full((build_context.num_envs,), math.inf, dtype=torch.float64, device=device)
            self.terms[name] = term
            self._events.append(
                _IntervalEvent(
                    term=term,
                    interval_range_s=tuple(cfg.interval_range_s),
                    read_program=read_program,
                    write_program=write_program,
                    reads={key: read_program.view(key) for key in term.reads},
                    buffers=buffers,
                    scratch={key: torch.empty_like(buffer) for key, buffer in buffers.items()},
                    deadlines=deadlines,
                )
            )

    def bind_context(self, ctx: ManagerContext) -> None:
        """Bind the live full-batch context after resolver construction."""
        self._context = ctx

    def reset(self, env_ids: torch.Tensor) -> None:
        """Resample only episode-reset rows without firing or changing other clocks."""
        if env_ids.numel() == 0:
            return
        for event in self._events:
            event.reschedule(env_ids, self._elapsed)

    def apply_interval(self, dt: float) -> None:
        """Advance the control clock and apply due events before physics.

        The no-due path performs only Python scalar operations per event: no
        tensor scan, deadline decrement, query execution, or device-to-host sync.
        Full-batch selection and earliest-deadline reduction occur only on a
        due event (or episode reset).
        """
        self._elapsed += dt
        # Repeated control-dt additions can land just below an exact deadline.
        # Use the same roundoff allowance for the scalar gate and row selection.
        cutoff = self._elapsed + max(1.0, abs(self._elapsed)) * 1e-12
        for event in self._events:
            if cutoff < event.earliest:
                continue
            if self._context is None:
                raise RuntimeError("EventManager.bind_context() must be called before applying events.")
            env_ids = torch.nonzero(event.deadlines <= cutoff, as_tuple=True)[0]
            event.read_program.execute(env_ids)
            compact = {key: scratch[: env_ids.numel()] for key, scratch in event.scratch.items()}
            event.term.dispatch(self._context, env_ids, event.reads, compact, *event.term.args)
            for key, buffer in event.buffers.items():
                buffer[env_ids] = compact[key]
            event.write_program.execute(env_ids)
            event.reschedule(env_ids, self._elapsed)


__all__ = ["EventCfg", "EventManager", "EventTerm"]
