# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Backend-neutral resolver for manager task programs.

Lowers explicit manager construction inputs into execution metadata: the
simulator read plan, the supplied live manager context, prepared term
arguments, and one typed call record per manager term (command hooks,
observations, rewards, terminations, simulator resets). Numerical executors —
currently the Torch executor in :mod:`motrix_env_core.manager.executor` —
consume this metadata and schedule the typed calls; no code generation or
dispatcher compilation happens here.
"""

from __future__ import annotations

import abc
import inspect
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any, get_args, get_origin, get_type_hints

import numpy as np
import torch

from motrix_env_core.manager.actions import ActionTermLayout
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.kernel_data import (
    is_kernel_data,
    validate_kernel_data,
)
from motrix_env_core.manager.metrics import MetricTerm
from motrix_env_core.manager.observations import (
    ObservationGroupEntry,
    ObservationPostprocessing,
    ObservationRuntime,
    ObsTerm,
)
from motrix_env_core.manager.parameter_tree import parameter_path
from motrix_env_core.manager.rewards import RewardRuntime, RewardTerm, RewardTermCfg
from motrix_env_core.manager.terminations import TerminationTerm
from motrix_env_core.manager.terms import (
    canonicalize_term_args,
    canonicalize_term_kwargs,
    validate_input_annotation,
    validate_model_declaration_value,
)
from motrix_env_core.observations import ObservationSpec
from motrix_env_core.sim import SimDataQuery
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.write import SimWrite

if TYPE_CHECKING:
    from motrix_env_core.manager.reset import SimResetTerm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Resolved layouts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimStateLayout:
    key: str
    shape: tuple[int, ...]
    consumers: tuple[str, ...]


@dataclass(frozen=True)
class ObservationTermLayout:
    name: str
    output_slice: slice


@dataclass(frozen=True)
class ObservationGroupLayout:
    name: str
    terms: tuple[ObservationTermLayout, ...]
    size: int


@dataclass(frozen=True)
class ScalarTermLayout:
    name: str
    index: int


@dataclass(frozen=True)
class MetricFieldLayout:
    name: str
    index: int
    dtype: torch.dtype


@dataclass(frozen=True)
class ManagerLayout:
    sim_states: tuple[SimStateLayout, ...]
    actions: tuple[ActionTermLayout, ...]
    observations: dict[str, ObservationGroupLayout]
    rewards: tuple[ScalarTermLayout, ...]
    terminations: tuple[ScalarTermLayout, ...]
    metric_fields: tuple[MetricFieldLayout, ...]
    metric_terms: tuple[ScalarTermLayout, ...]

    def dump(self) -> str:
        lines = [
            "sim_states:",
        ]
        lines.extend(
            f"  {sim_state.key}: shape={sim_state.shape} consumers={sim_state.consumers}"
            for sim_state in self.sim_states
        )
        lines.append("actions:")
        lines.extend(
            f"  {term.name}: input=[{term.input_slice.start}:{term.input_slice.stop}] actuators={term.actuator_names}"
            for term in self.actions
        )
        lines.append("observations:")
        lines.extend(
            f"  {group.name}.{term.name}: [{term.output_slice.start}:{term.output_slice.stop}]"
            for group in self.observations.values()
            for term in group.terms
        )
        lines.append("rewards:")
        lines.extend(f"  [{term.index}] {term.name}" for term in self.rewards)
        lines.append("terminations:")
        lines.extend(f"  [{term.index}] {term.name}" for term in self.terminations)
        lines.append("metric_terms:")
        lines.extend(f"  [{term.index}] {term.name}" for term in self.metric_terms)
        lines.append("metric_fields:")
        lines.extend(f"  [{metric.index}] dtype={metric.dtype} {metric.name}" for metric in self.metric_fields)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prepared arguments
# ---------------------------------------------------------------------------


class PreparedArg(abc.ABC):
    """Resolve one prepared parameter from this invocation's simulator mappings."""

    @abc.abstractmethod
    def resolve(
        self,
        sim_states: Mapping[str, torch.Tensor] | None,
        sim_writes: Mapping[str, torch.Tensor] | None = None,
    ) -> Any:
        """Return the numerical argument without retaining execution mappings."""


@dataclass(frozen=True)
class ConstantArg(PreparedArg):
    """Literal term argument passed through unchanged (strings, tensors...)."""

    value: Any

    def resolve(
        self,
        sim_states: Mapping[str, torch.Tensor] | None,
        sim_writes: Mapping[str, torch.Tensor] | None = None,
    ) -> Any:
        return self.value


@dataclass(frozen=True)
class SimArg(PreparedArg):
    """Term argument resolving to one sim read-program batched array."""

    key: str

    def resolve(
        self,
        sim_states: Mapping[str, torch.Tensor] | None,
        sim_writes: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if sim_states is None:
            raise ValueError(f"Manager query input {self.key!r} requires explicit sim_states.")
        return sim_states[self.key]


@dataclass(frozen=True)
class WriteArg(PreparedArg):
    """One event output buffer, keyed by its fixed declaration path."""

    key: str

    def resolve(
        self,
        sim_states: Mapping[str, torch.Tensor] | None,
        sim_writes: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if sim_writes is None:
            raise ValueError(f"Manager write output {self.key!r} requires explicit sim_writes.")
        return sim_writes[self.key]


@dataclass(frozen=True)
class MapArg(PreparedArg):
    """Prepared fixed mapping tree; no declaration scanning at invocation."""

    items: tuple[tuple[str, PreparedArg], ...]

    def resolve(
        self,
        sim_states: Mapping[str, torch.Tensor] | None,
        sim_writes: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        return {key: child.resolve(sim_states, sim_writes) for key, child in self.items}


@dataclass(frozen=True)
class CommandUpdateHook:
    """One command term's ``update`` hook (receiver + static function)."""

    receiver_key: str
    function: Callable

    def invoke(self, ctx: ManagerContext) -> None:
        receiver = ctx.commands[self.receiver_key]
        self.function(receiver, ctx)


@dataclass(frozen=True)
class CommandAdvanceHook:
    """One command term's ``advance`` hook (receiver + static function)."""

    receiver_key: str
    function: Callable


@dataclass(frozen=True)
class CommandResetHook:
    """One command term's ``reset`` hook (receiver + static function)."""

    receiver_key: str
    function: Callable


@dataclass(frozen=True)
class FunctionCall:
    """Prepared numerical invocation resolving queries from each execution's maps."""

    function: Callable
    args: tuple[PreparedArg, ...]
    kwargs: dict[str, PreparedArg] = field(default_factory=dict, kw_only=True)

    def invoke(
        self,
        *runtime_args: Any,
        sim_states: Mapping[str, torch.Tensor] | None = None,
        sim_writes: Mapping[str, torch.Tensor] | None = None,
    ) -> Any:
        args = tuple(arg.resolve(sim_states, sim_writes) for arg in self.args)
        kwargs = {name: arg.resolve(sim_states, sim_writes) for name, arg in self.kwargs.items()}
        return self.function(*runtime_args, *args, **kwargs)


@dataclass(frozen=True)
class TermCall(FunctionCall):
    """A resolved invocation bound to the context supplied at execution time."""

    def invoke(
        self,
        ctx: ManagerContext,
        *outputs: torch.Tensor | Mapping[str, torch.Tensor] | None,
        sim_states: Mapping[str, torch.Tensor] | None = None,
        sim_writes: Mapping[str, torch.Tensor] | None = None,
    ) -> Any:
        return super().invoke(ctx, *outputs, sim_states=sim_states, sim_writes=sim_writes)


@dataclass(frozen=True)
class MetricTermCall(TermCall):
    """One independently configured metric sampled before command advance."""

    name: str


@dataclass(frozen=True)
class TerminationTermCall(TermCall):
    """One condition contributing to the termination or timeout union."""

    time_out: bool = False


@dataclass(frozen=True)
class ObservationTermCall(TermCall):
    """One observation term call writing its group slice."""

    group: str
    name: str
    postprocessing: ObservationPostprocessing = ObservationPostprocessing()

    def sample(
        self, ctx: ManagerContext, env_ids: torch.Tensor | None, *, sim_states: Mapping[str, torch.Tensor] | None
    ) -> torch.Tensor:
        value = self.invoke(ctx, sim_states=sim_states)
        return value if env_ids is None else value[env_ids]

    def observe(
        self, ctx: ManagerContext, out: torch.Tensor, *, sim_states: Mapping[str, torch.Tensor] | None = None
    ) -> None:
        out.copy_(self.sample(ctx, None, sim_states=sim_states))
        self.postprocessing.apply(ctx, out)


class RuntimeObservationCall(ObservationTermCall):
    """A sensor samples compact reset rows itself instead of slicing a full projection."""

    def sample(
        self, ctx: ManagerContext, env_ids: torch.Tensor | None, *, sim_states: Mapping[str, torch.Tensor] | None
    ) -> torch.Tensor:
        return self.invoke(ctx, env_ids, sim_states=sim_states)


def infer_observation_size(
    call: ObservationTermCall, ctx: ManagerContext, *, sim_states: Mapping[str, torch.Tensor] | None = None
) -> int:
    """Probe a pure raw dispatch with real inputs without consuming its RNG draws.

    The caller supplies a valid context. As in normal observation execution,
    dispatch must not mutate its inputs; probing does not isolate side effects.
    Postprocessing and history publication are deliberately not executed.
    """
    label = f"Manager observation {call.group}.{call.name}"
    if isinstance(call, RuntimeObservationCall):
        raise ValueError(f"{label} needs a real initial sample for shape inference.")
    devices: set[int] = set()
    visited: set[int] = set()

    def collect(value: Any) -> None:
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, torch.Tensor):
            if value.device.type == "cuda":
                devices.add(value.device.index if value.device.index is not None else torch.cuda.current_device())
        elif is_dataclass(value) and not isinstance(value, type):
            for item in fields(value):
                collect(getattr(value, item.name))
        elif isinstance(value, Mapping):
            for item in value.values():
                collect(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                collect(item)

    collect((ctx, call.args, call.kwargs, sim_states))
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=sorted(devices)):
            value = call.invoke(ctx, sim_states=sim_states)
    except Exception as error:
        raise ValueError(f"{label} cannot probe a fixed (N, D) shape: {error}") from error
    return observation_width(call, value, ctx.env_id.shape[0])


def observation_width(call: ObservationTermCall, value: torch.Tensor, rows: int) -> int:
    label = f"Manager observation {call.group}.{call.name}"
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{label} must return a torch.Tensor, got {type(value).__name__}.")
    if value.ndim != 2 or value.shape[0] != rows or value.shape[1] <= 0:
        raise ValueError(f"{label} must return shape (N, D) with N={rows} and D > 0, got {tuple(value.shape)}.")
    return value.shape[1]


@dataclass(frozen=True)
class SimResetTermCall(TermCall):
    """One simulator reset call (write offsets stay on ResolvedSimReset)."""


@dataclass(frozen=True)
class ResolvedSimReset:
    call: SimResetTermCall
    sim_writes_type: str
    output_offset: int
    output_count: int


@dataclass(frozen=True)
class ResolvedResetProgram:
    """Shape-independent reset schedule over the persistent live context."""

    context: ManagerContext
    sim_states: Mapping[str, torch.Tensor]
    command_updates: tuple[CommandUpdateHook, ...]
    episode_reset_calls: tuple[TermCall, ...]
    command_reset_hooks: tuple[CommandResetHook, ...]
    sim_reset_terms: tuple[ResolvedSimReset, ...]


@dataclass(frozen=True)
class ResolvedManagerProgram:
    """Resolved execution metadata for one manager environment.

    The phase sequences encode the execution contract structurally: evaluate
    runs post-physics events, command updates, terminations, reward updates,
    rewards and independent metrics, then command
    advances (declaration order within each phase); observe iterates the
    per-group observation calls. Reset execution belongs to
    ``ResolvedResetProgram`` and ``ResetManager``. Reward and termination
    calls follow ``ManagerLayout.rewards``/``terminations`` column order.

    ``context`` is the live :class:`ManagerContext` host instance handed to
    every term; its tensors and mapping entries alias the environment's
    persistent state, so it is built once and never rebuilt.
    """

    layout: ManagerLayout
    context: ManagerContext
    sim_states: Mapping[str, torch.Tensor]
    command_updates: tuple[CommandUpdateHook, ...]
    rewards: tuple[TermCall, ...]
    terminations: tuple[TerminationTermCall, ...]
    command_advances: tuple[CommandAdvanceHook, ...]
    observations: dict[str, tuple[ObservationTermCall, ...]]
    metrics: tuple[MetricTermCall, ...] = ()
    reward_updates: tuple[TermCall, ...] = ()


__all__ = [
    "ActionTermLayout",
    "CommandAdvanceHook",
    "CommandResetHook",
    "CommandUpdateHook",
    "ConstantArg",
    "FunctionCall",
    "MapArg",
    "WriteArg",
    "ManagerLayout",
    "ManagerProgramResolver",
    "MetricFieldLayout",
    "MetricTermCall",
    "ObservationGroupLayout",
    "ObservationTermCall",
    "ManagerTermResolver",
    "resolve_observation_calls",
    "ObservationTermLayout",
    "PreparedArg",
    "ResolvedManagerProgram",
    "ResolvedResetProgram",
    "ResolvedSimReset",
    "TermCall",
    "ScalarTermLayout",
    "SimArg",
    "SimStateLayout",
    "SimResetTermCall",
    "TerminationTermCall",
]


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------


class ManagerTermResolver:
    """Resolve numerical Manager terms against an explicit simulator query map."""

    def __init__(
        self,
        query_keys: Mapping[SimDataQuery, str] | None = None,
        sim_model_params: Mapping[SimModelDeclaration, Any] | None = None,
    ) -> None:
        self._query_keys = {} if query_keys is None else dict(query_keys)
        self._sim_model_params = {} if sim_model_params is None else dict(sim_model_params)

    def resolve_observation(
        self,
        group: str,
        name: str,
        term: ObsTerm,
        *,
        postprocessing: ObservationPostprocessing = ObservationPostprocessing(),
    ) -> ObservationTermCall:
        label = f"{group}.{name}"
        dispatch = term.dispatch
        if isinstance(dispatch, ObservationRuntime):
            call_type = RuntimeObservationCall
            context = f"Manager observation {label}"
            validate_kernel_data(dispatch, context=context)
            function = dispatch.compute
            compute = tuple(inspect.signature(function).parameters.values())
            for hook, params, ids_type in (
                (function, compute[:2], torch.Tensor | None),
                (dispatch.reset, tuple(inspect.signature(dispatch.reset).parameters.values()), torch.Tensor),
            ):
                hints = get_type_hints(hook, include_extras=True)
                if tuple(hints.get(p.name) for p in params) != (ManagerContext, ids_type) or any(
                    p.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    for p in params
                ):
                    raise TypeError(f"{context} {hook.__name__} requires (ctx: ManagerContext, env_ids: {ids_type}).")
            args = self._resolve_function_args(function, compute[2:], term.args, term.kwargs, context=context)
        else:
            call_type = ObservationTermCall
            function = dispatch
            args = self._resolve_dispatch_args("observation", label, function, term)
        kwargs = {
            key: self._resolve_term_arg(value, path=parameter_path("params", key)) for key, value in term.kwargs.items()
        }
        if get_type_hints(function, include_extras=True).get("return") is not torch.Tensor:
            raise TypeError(f"Manager observation {label} must annotate its return as torch.Tensor.")
        return call_type(
            function=function,
            args=args,
            kwargs=kwargs,
            group=group,
            name=name,
            postprocessing=postprocessing,
        )

    def resolve_reward_dispatch(self, name: str, term: RewardTerm) -> TermCall:
        """Bind declared inputs once, to either a plain reward or a runtime update."""
        function = term.dispatch.update if isinstance(term.dispatch, RewardRuntime) else term.dispatch
        args = self._resolve_dispatch_args("reward", name, function, term)
        kwargs = {
            key: self._resolve_term_arg(value, path=parameter_path("params", key)) for key, value in term.kwargs.items()
        }
        return TermCall(function, args, kwargs=kwargs)

    def resolve_reward(self, name: str, term: RewardTerm) -> TermCall:
        """Resolve scoring only; the manager schedules state updates separately."""
        if isinstance(term.dispatch, RewardRuntime):
            return TermCall(term.dispatch.compute, ())
        return self.resolve_reward_dispatch(name, term)

    def resolve_metric(self, name: str, term: MetricTerm) -> MetricTermCall:
        args = self._resolve_dispatch_args("metric", name, term.dispatch, term)
        if get_type_hints(term.dispatch, include_extras=True).get("return") is not torch.Tensor:
            raise TypeError(f"Manager metric {name} must annotate its return as torch.Tensor.")
        return MetricTermCall(
            function=term.dispatch,
            args=args,
            name=name,
            kwargs={
                key: self._resolve_term_arg(value, path=parameter_path("params", key))
                for key, value in term.kwargs.items()
            },
        )

    def resolve_termination(self, name: str, term: TerminationTerm) -> TerminationTermCall:
        return TerminationTermCall(
            function=term.dispatch,
            args=self._resolve_dispatch_args("termination", name, term.dispatch, term),
            time_out=term.time_out,
            kwargs={
                name: self._resolve_term_arg(value, path=parameter_path("params", name))
                for name, value in term.kwargs.items()
            },
        )

    def _resolve_dispatch_args(
        self,
        group: str,
        name: str,
        function: Callable[..., Any],
        term: RewardTerm | TerminationTerm | ObsTerm | MetricTerm,
    ) -> tuple[PreparedArg, ...]:
        parameters = tuple(inspect.signature(function).parameters.values())
        if (
            not parameters
            or parameters[0].kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            or get_type_hints(function, include_extras=True).get(parameters[0].name) is not ManagerContext
        ):
            raise TypeError(
                f"Manager {group} {name} dispatch must annotate its first parameter as ManagerContext "
                f"(conventionally named ctx)."
            )
        return self._resolve_function_args(
            function, parameters[1:], term.args, term.kwargs, context=f"Manager {group} {name}"
        )

    def _resolve_function_args(
        self,
        function: Callable,
        parameters: tuple[inspect.Parameter, ...],
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        *,
        context: str,
    ) -> tuple[PreparedArg, ...]:
        positional_count = len(args)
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
                f"{context} dispatch must match its positional args and keyword parameters {tuple(kwargs)}; "
                f"got {tuple(parameter.name for parameter in parameters)}."
            )
        annotations = get_type_hints(function, include_extras=True)
        arguments = tuple(zip((parameter.name for parameter in parameters), args)) + tuple(kwargs.items())
        for parameter_name, value in arguments:
            self.validate_input_annotation(
                value, annotations.get(parameter_name), context=f"{context}.{parameter_name}"
            )

        return tuple(self._resolve_term_arg(value, path=f"args[{index}]") for index, value in enumerate(args))

    def validate_input_annotation(
        self, value: Any, annotation: Any, *, context: str, _mapping_leaf: bool = False
    ) -> None:
        if isinstance(value, Mapping):
            arguments = get_args(annotation)
            if get_origin(annotation) not in (Mapping, dict) or len(arguments) != 2 or arguments[0] is not str:
                raise TypeError(f"{context}: mapping input requires annotation Mapping[str, ValueType].")
            for key, child in value.items():
                self.validate_input_annotation(
                    child, arguments[1], context=parameter_path(context, key), _mapping_leaf=True
                )
        elif isinstance(value, SimModelDeclaration):
            resolved = self._resolve_term_arg(value).value
            validate_input_annotation(resolved, annotation, context=context)
        elif isinstance(value, (SimDataQuery, SimWrite)):
            if annotation is not torch.Tensor:
                raise TypeError(f"{context}: typed sim input/output requires annotation Tensor.")
        elif _mapping_leaf:
            # Mapping leaf annotations describe the complete value tree, including
            # literal tensors/scalars, not just deferred simulator declarations.
            if get_origin(annotation) in (Mapping, dict):
                raise TypeError(f"{context}: expected a Mapping value.")
            if annotation is Any or annotation is None or not isinstance(annotation, type):
                raise TypeError(f"{context}: mapping leaves require a concrete value annotation.")
            if not isinstance(value, annotation):
                raise TypeError(f"{context}: expected {annotation.__name__}, got {type(value).__name__}.")

    def resolve_function(
        self,
        function: Callable[..., torch.Tensor],
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        context: str = "Function",
    ) -> FunctionCall:
        """Prepare a context-free Tensor function without reading live simulator inputs."""
        if not inspect.isfunction(function):
            raise TypeError(f"{context} dispatch must be a Python function.")
        args = canonicalize_term_args(args, context=context)
        kwargs = canonicalize_term_kwargs({} if kwargs is None else kwargs, context=context)
        parameters = tuple(inspect.signature(function).parameters.values())
        prepared_args = self._resolve_function_args(function, parameters, args, kwargs, context=context)
        if get_type_hints(function, include_extras=True).get("return") is not torch.Tensor:
            raise TypeError(f"{context} must annotate its return as torch.Tensor.")
        return FunctionCall(
            function,
            prepared_args,
            kwargs={
                key: self._resolve_term_arg(value, path=parameter_path("params", key)) for key, value in kwargs.items()
            },
        )

    # -- argument resolution ---------------------------------------------------

    def _resolve_term_arg(self, value: Any, *, path: str = "") -> PreparedArg:
        """Resolve one manager term argument into a prepared descriptor.

        Carrier dataclass and tensor/ndarray arguments pass through as
        constants: Dynamo traces their attribute access and tensor ops
        directly. Float-like numpy scalars normalize to Python floats;
        simulator queries resolve to their read-program batched array; every
        other value is a literal constant.
        """
        if isinstance(value, Mapping):
            return MapArg(
                tuple(
                    (key, self._resolve_term_arg(child, path=parameter_path(path, key))) for key, child in value.items()
                )
            )
        if isinstance(value, SimWrite):
            return WriteArg(path)
        if isinstance(value, SimModelDeclaration):
            if value not in self._sim_model_params:
                raise ValueError(f"Manager model input {value!r} has no compiled binding")
            return ConstantArg(
                validate_model_declaration_value(self._sim_model_params[value], context="Manager model declaration")
            )
        if is_kernel_data(value):
            return ConstantArg(value)
        if isinstance(value, (torch.Tensor, np.ndarray)):
            return ConstantArg(value)
        if isinstance(value, np.floating):
            return ConstantArg(float(value))
        if isinstance(value, SimDataQuery):
            # A query passed as a term argument resolves to its registered
            # read-program batched view; the dispatch receives the array in
            # the argument's position.
            if value not in self._query_keys:
                raise ValueError(f"Manager term query {value!r} has no declared input binding")
            return SimArg(self._query_keys[value])
        return ConstantArg(value)


def resolve_observation_calls(
    terms: dict[str, dict[str, ObsTerm]],
    query_keys: Mapping[SimDataQuery, str] | None = None,
    sim_model_params: Mapping[SimModelDeclaration, Any] | None = None,
) -> dict[str, dict[str, ObservationTermCall]]:
    """Resolve observation dependencies without invoking dispatches or probing widths."""
    resolver = ManagerTermResolver(query_keys, sim_model_params=sim_model_params)
    return {
        group_name: {name: resolver.resolve_observation(group_name, name, term) for name, term in group.items()}
        for group_name, group in terms.items()
    }


class ManagerProgramResolver:
    """Resolve one fixed manager config into executor-neutral metadata."""

    def __init__(
        self,
        *,
        read_views: Mapping[str, torch.Tensor],
        term_query_keys: Mapping[SimDataQuery, str],
        model_values: Mapping[SimModelDeclaration, Any],
    ) -> None:
        self._readviews = read_views
        self._term_resolver = ManagerTermResolver(term_query_keys, sim_model_params=model_values)

    def resolve_reset_program(
        self,
        *,
        context: ManagerContext,
        episode_reset_calls: tuple[TermCall, ...],
        sim_reset_terms: dict[str, SimResetTerm],
        reward_terms: Mapping[str, RewardTerm],
        observation_terms: Mapping[str, Mapping[str, ObsTerm]],
    ) -> ResolvedResetProgram:
        reward_resets = tuple(
            TermCall(term.dispatch.reset, ())
            for term in reward_terms.values()
            if isinstance(term.dispatch, RewardRuntime)
        )
        observation_resets = tuple(
            TermCall(term.dispatch.reset, ())
            for group in observation_terms.values()
            for term in group.values()
            if isinstance(term.dispatch, ObservationRuntime)
        )
        return ResolvedResetProgram(
            context=context,
            sim_states=self._readviews,
            command_updates=self._resolve_command_updates(context),
            episode_reset_calls=episode_reset_calls + reward_resets + observation_resets,
            command_reset_hooks=self._resolve_command_resets(context),
            sim_reset_terms=self._resolve_sim_resets(sim_reset_terms),
        )

    def build(
        self,
        *,
        context: ManagerContext,
        action_layout: tuple[ActionTermLayout, ...],
        reward_cfgs: Mapping[str, RewardTermCfg],
        reward_terms: dict[str, RewardTerm],
        termination_terms: dict[str, TerminationTerm],
        observation_groups: dict[str, ObservationGroupEntry],
        observation_spec: ObservationSpec,
        metric_terms: dict[str, MetricTerm] | None = None,
    ) -> ResolvedManagerProgram:
        build_started = perf_counter()
        command_updates = self._resolve_command_updates(context)
        command_advances = self._resolve_command_advances(context)
        observation_terms, observation_layout = self._build_observation_layouts(observation_groups)
        reward_updates, reward_calls, reward_layout = self._resolve_rewards(reward_cfgs, reward_terms)
        termination_calls, termination_layout = self._resolve_terminations(termination_terms)
        metric_calls = tuple(
            self._term_resolver.resolve_metric(name, term) for name, term in (metric_terms or {}).items()
        )
        num_envs = context.env_id.numel()
        per_env_metric_layout = tuple(
            MetricFieldLayout(name, index, value.dtype)
            for index, (name, value) in enumerate(context.metrics.items())
            if value.shape in {(num_envs,), (num_envs, 1)}
        )
        self._validate_observation_spaces(observation_groups, observation_spec)

        layout = ManagerLayout(
            sim_states=tuple(
                SimStateLayout(
                    key=key,
                    shape=value.shape[1:],
                    consumers=("explicit query bindings",),
                )
                for key, value in self._readviews.items()
            ),
            actions=action_layout,
            observations=observation_layout,
            rewards=reward_layout,
            terminations=termination_layout,
            metric_fields=per_env_metric_layout,
            metric_terms=tuple(ScalarTermLayout(call.name, index) for index, call in enumerate(metric_calls)),
        )
        call_count = (
            len(command_updates)
            + len(command_advances)
            + sum(len(terms) for terms in observation_terms.values())
            + len(reward_calls)
            + len(reward_updates)
            + len(termination_calls)
            + len(metric_calls)
        )
        logger.info(
            "Manager program: resolve finished in %.3fs (%d term calls)",
            perf_counter() - build_started,
            call_count,
        )
        return ResolvedManagerProgram(
            layout=layout,
            context=context,
            sim_states=self._readviews,
            command_updates=command_updates,
            reward_updates=reward_updates,
            rewards=reward_calls,
            terminations=termination_calls,
            command_advances=command_advances,
            observations=observation_terms,
            metrics=metric_calls,
        )

    # -- resets -------------------------------------------------------------

    def _resolve_sim_resets(self, terms: dict[str, SimResetTerm]) -> tuple[ResolvedSimReset, ...]:
        resolved = []
        output_offset = 0
        for index, (name, term) in enumerate(terms.items()):
            writes = term.writes
            outputs = tuple(writes)
            resolved.append(self._resolve_sim_reset(name, term, index, output_offset, outputs, writes))
            output_offset += len(outputs)
        return tuple(resolved)

    def _resolve_sim_reset(
        self,
        name: str,
        term: SimResetTerm,
        term_index: int,
        output_offset: int,
        fields: tuple[str, ...],
        descriptors: object,
    ) -> ResolvedSimReset:
        function = term.dispatch
        parameters = tuple(inspect.signature(function).parameters.values())
        runtime_count = 2
        positional_count = runtime_count + len(term.args)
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
                f"Manager simulator reset term {name!r} dispatch must take a ManagerContext parameter, a "
                "torch.Tensor env-ids parameter, "
                f"and {len(term.args)} positional args plus keyword parameters {tuple(term.kwargs)}; got "
                f"{tuple(parameter.name for parameter in parameters)}."
            )
        annotations = get_type_hints(function, include_extras=True)
        if annotations.get(parameters[0].name) is not ManagerContext:
            raise TypeError(
                f"Manager simulator reset term {name!r} dispatch must annotate its first parameter as "
                "ManagerContext (conventionally named ctx)."
            )
        if annotations.get(parameters[1].name) is not torch.Tensor:
            raise TypeError(f"Manager simulator reset term {name!r} must annotate env_ids as torch.Tensor.")
        arguments = tuple(zip((parameter.name for parameter in parameters[runtime_count:]), term.args)) + tuple(
            term.kwargs.items()
        )
        for parameter_name, value in arguments:
            self._term_resolver.validate_input_annotation(
                value, annotations.get(parameter_name), context=f"reset.{name}.{parameter_name}"
            )
        dispatcher = function
        args = tuple(self._resolve_term_arg(value, path=f"args[{index}]") for index, value in enumerate(term.args))
        return ResolvedSimReset(
            SimResetTermCall(
                function=dispatcher,
                args=args,
                kwargs={
                    key: self._resolve_term_arg(value, path=parameter_path("params", key))
                    for key, value in term.kwargs.items()
                },
            ),
            f"sim_reset_{name}_writes",
            output_offset,
            len(fields),
        )

    # -- layouts ------------------------------------------------------------

    def _resolve_command_updates(self, context: ManagerContext) -> tuple[CommandUpdateHook, ...]:
        hooks = []
        for name, command_term in context.commands.items():
            function = type(command_term).update
            self._validate_command_hook(name, function, "update")
            hooks.append(CommandUpdateHook(name, function))
        return tuple(hooks)

    def _resolve_command_advances(self, context: ManagerContext) -> tuple[CommandAdvanceHook, ...]:
        hooks = []
        for name, command_term in context.commands.items():
            function = type(command_term).advance
            self._validate_command_hook(name, function, "advance")
            hooks.append(CommandAdvanceHook(name, function))
        return tuple(hooks)

    def _resolve_command_resets(self, context: ManagerContext) -> tuple[CommandResetHook, ...]:
        hooks = []
        for name, command_term in context.commands.items():
            function = type(command_term).reset
            self._validate_command_hook(name, function, "reset")
            hooks.append(CommandResetHook(name, function))
        return tuple(hooks)

    def _validate_command_hook(self, name: str, function: Any, function_name: str) -> None:
        if not inspect.isfunction(function):
            raise TypeError(f"Manager term command.{name} {function_name} must be a static function.")
        parameters = tuple(inspect.signature(function).parameters.values())
        if not parameters:
            raise TypeError(f"Manager term command.{name} {function_name} must declare a receiver parameter.")
        ctx_parameters = parameters[1:]
        if not ctx_parameters:
            raise TypeError(f"Manager term command.{name} {function_name} must declare a ManagerContext parameter.")
        argument_parameters = ctx_parameters[1:]
        annotations = get_type_hints(function, include_extras=True)
        if annotations.get(ctx_parameters[0].name) is not ManagerContext:
            raise TypeError(
                f"Manager term command.{name} {function_name} must annotate its first parameter after the "
                "receiver as ManagerContext (conventionally named ctx)."
            )
        if function_name == "reset":
            if len(argument_parameters) != 2 or any(
                annotations.get(parameter.name) is not torch.Tensor for parameter in argument_parameters
            ):
                raise TypeError(
                    f"Manager term command.{name} reset must take annotated torch.Tensor env_ids and episode_reset."
                )
        elif argument_parameters:
            raise TypeError(
                f"Manager term command.{name} {function_name} has unsupported dependency parameters "
                f"{[parameter.name for parameter in argument_parameters]}; declare simulator Query inputs "
                "through the CommandCfg.simbinding property."
            )

    # -- observations --------------------------------------------------------

    def _build_observation_layouts(
        self,
        groups: dict[str, ObservationGroupEntry],
    ) -> tuple[dict[str, tuple[ObservationTermCall, ...]], dict[str, ObservationGroupLayout]]:
        resolved_groups = {}
        layout_groups = {}
        for group_name, group in groups.items():
            terms = []
            layouts = []
            offset = 0
            for entry in group.terms:
                terms.append(entry.call)
                output_slice = slice(offset, offset + entry.size)
                layouts.append(ObservationTermLayout(entry.name, output_slice))
                offset = output_slice.stop
            if offset != group.size:
                raise RuntimeError(f"Observation group {group_name!r} resolved width changed during resolution.")
            resolved_groups[group_name] = tuple(terms)
            layout_groups[group_name] = ObservationGroupLayout(group_name, tuple(layouts), group.size)
        return resolved_groups, layout_groups

    # -- rewards and terminations --------------------------------------------

    def _resolve_rewards(
        self,
        reward_cfgs: Mapping[str, RewardTermCfg],
        reward_terms: dict[str, RewardTerm],
    ) -> tuple[tuple[TermCall, ...], tuple[TermCall, ...], tuple[ScalarTermLayout, ...]]:
        # Contract: indices follow the reward_terms declaration order, which
        # is also the column order of RewardManager's per-term buffers.
        updates = []
        terms = []
        layout = []
        for index, (name, term) in enumerate(reward_terms.items()):
            if isinstance(term.dispatch, RewardRuntime):
                updates.append(self._term_resolver.resolve_reward_dispatch(name, term))
            terms.append(self._term_resolver.resolve_reward(name, term))
            layout.append(ScalarTermLayout(name, index))
            try:
                float(reward_cfgs[name].weight)
            except (TypeError, ValueError) as error:
                raise TypeError(f"Manager reward term reward.{name} weight must be float-compatible.") from error
        return tuple(updates), tuple(terms), tuple(layout)

    def _resolve_terminations(
        self,
        termination_terms: dict[str, TerminationTerm],
    ) -> tuple[tuple[TerminationTermCall, ...], tuple[ScalarTermLayout, ...]]:
        # Contract: indices follow the termination_terms declaration order,
        # which is also the column order of TerminationManager's term_masks buffer.
        terms = []
        layout = []
        for index, (name, term) in enumerate(termination_terms.items()):
            terms.append(self._term_resolver.resolve_termination(name, term))
            layout.append(ScalarTermLayout(name, index))
        return tuple(terms), tuple(layout)

    def _resolve_term_arg(self, value: Any, *, path: str = "") -> PreparedArg:
        return self._term_resolver._resolve_term_arg(value, path=path)

    def _validate_observation_spaces(self, groups: dict[str, ObservationGroupEntry], spec: ObservationSpec) -> None:
        if spec.groups.keys() != groups.keys():
            raise ValueError("Environment observation groups must match the manager config's groups.")
        for name, group in groups.items():
            space = spec[name].space
            expected = group.output_shape
            if space.shape != expected:
                raise ValueError(
                    f"Observation group {name!r} space has shape {space.shape}, manager config produces {expected}."
                )
            if space.dtype != np.dtype(np.float32):
                raise TypeError(f"Manager observation group {name!r} space must use float32 dtype.")
