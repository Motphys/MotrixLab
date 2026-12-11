# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Backend-neutral resolver for manager task programs.

Lowers one constructed manager environment into its execution metadata: the
simulator read plan, the live manager context handed to terms, prepared term
arguments, and one typed call record per manager term (command hooks,
observations, rewards, terminations, simulator resets). Numerical executors —
currently the Torch executor in :mod:`motrix_env_core.torch_manager` —
consume this metadata and schedule the typed calls; no code generation or
dispatcher compilation happens here.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, get_args, get_origin, get_type_hints

import numpy as np
import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.kernel_data import (
    is_kernel_data,
    iter_leaves,
    leaf_value_type,
)
from motrix_env_core.manager.observations import ObservationGroupEntry, ObservationPostprocessing, ObsTerm
from motrix_env_core.manager.rewards import RewardTerm
from motrix_env_core.manager.terminations import TerminationTerm
from motrix_env_core.observations import ObservationSpec
from motrix_env_core.sim import ReadProgram, SimDataQuery

if TYPE_CHECKING:
    from motrix_env_core.manager.sim_reset import ResetTerm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Resolved layouts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimInputLayout:
    key: str
    shape: tuple[int, ...]
    consumers: tuple[str, ...]


@dataclass(frozen=True)
class ActionTermLayout:
    name: str
    input_slice: slice
    actuator_names: tuple[str, ...] | None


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
    sim_inputs: tuple[SimInputLayout, ...]
    actions: tuple[ActionTermLayout, ...]
    observations: dict[str, ObservationGroupLayout]
    rewards: tuple[ScalarTermLayout, ...]
    terminations: tuple[ScalarTermLayout, ...]
    metrics: tuple[MetricFieldLayout, ...]

    def dump(self) -> str:
        lines = [
            "sim_inputs:",
        ]
        lines.extend(
            f"  {sim_input.key}: shape={sim_input.shape} consumers={sim_input.consumers}"
            for sim_input in self.sim_inputs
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
        lines.append("metrics:")
        lines.extend(f"  [{metric.index}] dtype={metric.dtype} {metric.name}" for metric in self.metrics)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prepared arguments
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstantArg:
    """Literal term argument passed through unchanged (strings, tensors...)."""

    value: Any


@dataclass(frozen=True)
class SimArg:
    """Term argument resolving to one sim read-program batched array."""

    key: str


PreparedArg = ConstantArg | SimArg


@dataclass(frozen=True)
class CommandUpdateHook:
    """One command term's ``update`` hook (receiver + static function)."""

    receiver_key: str
    function: Callable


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
class TermCall:
    """A resolved invocation bound to the context supplied at execution time."""

    function: Callable
    args: tuple[PreparedArg, ...]
    kwargs: dict[str, PreparedArg] = field(default_factory=dict, kw_only=True)

    def invoke(self, ctx: ManagerContext, *outputs: torch.Tensor | Mapping[str, torch.Tensor]) -> Any:
        args = tuple(ctx.sim[arg.key] if isinstance(arg, SimArg) else arg.value for arg in self.args)
        kwargs = {name: ctx.sim[arg.key] if isinstance(arg, SimArg) else arg.value for name, arg in self.kwargs.items()}
        return self.function(ctx, *outputs, *args, **kwargs)


@dataclass(frozen=True)
class RewardTermCall(TermCall):
    """One reward term call with its resolver-assigned buffer column."""

    index: int


@dataclass(frozen=True)
class TerminationTermCall(TermCall):
    """One termination term call with its resolver-assigned buffer column."""

    index: int


@dataclass(frozen=True)
class ObservationTermCall(TermCall):
    """One observation term call writing its group slice."""

    group: str
    name: str
    postprocessing: ObservationPostprocessing = ObservationPostprocessing()

    def observe(self, ctx: ManagerContext, out: torch.Tensor) -> None:
        out.copy_(self.invoke(ctx))
        self.postprocessing.apply(ctx, out)


def infer_observation_size(call: ObservationTermCall, ctx: ManagerContext) -> int:
    """Probe a pure raw dispatch with real inputs without consuming its RNG draws.

    The caller supplies a valid context. As in normal observation execution,
    dispatch must not mutate its inputs; probing does not isolate side effects.
    Postprocessing and history publication are deliberately not executed.
    """
    label = f"Manager observation {call.group}.{call.name}"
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

    collect((ctx, call.args, call.kwargs))
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=sorted(devices)):
            value = call.invoke(ctx)
    except Exception as error:
        raise ValueError(f"{label} cannot probe a fixed (N, D) shape: {error}") from error
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{label} must return a torch.Tensor, got {type(value).__name__}.")
    if value.ndim != 2 or value.shape[0] != ctx.env_id.shape[0] or value.shape[1] <= 0:
        raise ValueError(
            f"{label} must return shape (N, D) with N={ctx.env_id.shape[0]} and D > 0, got {tuple(value.shape)}."
        )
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
    command_updates: tuple[CommandUpdateHook, ...]
    command_reset_hooks: tuple[CommandResetHook, ...]
    sim_reset_terms: tuple[ResolvedSimReset, ...]


@dataclass(frozen=True)
class ResolvedManagerProgram:
    """Resolved execution metadata for one manager environment.

    The phase sequences encode the execution contract structurally: evaluate
    runs command updates, then rewards, then terminations, then command
    advances (declaration order within each phase); observe iterates the
    per-group observation calls; reset runs the command reset hooks followed
    by the simulator reset terms. Reward and termination indices match
    ``ManagerLayout.rewards``/``terminations`` ordering.

    ``context`` is the live :class:`ManagerContext` host instance handed to
    every term; its tensors and mapping entries alias the environment's
    persistent state, so it is built once and never rebuilt.
    """

    sim_data: ReadProgram
    layout: ManagerLayout
    context: ManagerContext
    command_updates: tuple[CommandUpdateHook, ...]
    rewards: tuple[RewardTermCall, ...]
    terminations: tuple[TerminationTermCall, ...]
    command_advances: tuple[CommandAdvanceHook, ...]
    command_reset_hooks: tuple[CommandResetHook, ...]
    sim_reset_terms: tuple[ResolvedSimReset, ...]
    observations: dict[str, tuple[ObservationTermCall, ...]]


__all__ = [
    "ActionTermLayout",
    "CommandAdvanceHook",
    "CommandResetHook",
    "CommandUpdateHook",
    "ConstantArg",
    "ManagerLayout",
    "ManagerProgramResolver",
    "MetricFieldLayout",
    "ObservationGroupLayout",
    "ObservationTermCall",
    "ManagerTermResolver",
    "ObservationTermLayout",
    "PreparedArg",
    "ResolvedManagerProgram",
    "ResolvedResetProgram",
    "ResolvedSimReset",
    "TermCall",
    "RewardTermCall",
    "ScalarTermLayout",
    "SimArg",
    "SimInputLayout",
    "SimResetTermCall",
    "TerminationTermCall",
]


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ManagerSimInput:
    """One compiled simulator input exposed through ``ManagerContext.sim``."""

    value: torch.Tensor
    query: SimDataQuery


def _manager_sim_inputs(sim_data: ReadProgram) -> Mapping[str, ManagerSimInput]:
    inputs = {key: ManagerSimInput(sim_data.view(key), sim_data.query(key)) for key in sim_data.keys}
    return MappingProxyType(inputs)


class ManagerTermResolver:
    """Resolve numerical Manager terms against an explicit simulator query map."""

    def __init__(self, query_keys: Mapping[SimDataQuery, str] | None = None) -> None:
        self._query_keys = {} if query_keys is None else dict(query_keys)

    def resolve_observation(
        self,
        group: str,
        name: str,
        term: ObsTerm,
        *,
        postprocessing: ObservationPostprocessing = ObservationPostprocessing(),
    ) -> ObservationTermCall:
        args = self._resolve_dispatch_args("observation", f"{group}.{name}", term)
        if get_type_hints(term.dispatch, include_extras=True).get("return") is not torch.Tensor:
            raise TypeError(f"Manager observation {group}.{name} must annotate its return as torch.Tensor.")
        return ObservationTermCall(
            function=term.dispatch,
            args=args,
            kwargs={key: self._resolve_term_arg(value) for key, value in term.kwargs.items()},
            group=group,
            name=name,
            postprocessing=postprocessing,
        )

    def resolve_reward(self, name: str, index: int, term: RewardTerm) -> RewardTermCall:
        return RewardTermCall(
            function=term.dispatch,
            args=self._resolve_dispatch_args("reward", name, term),
            index=index,
            kwargs={name: self._resolve_term_arg(value) for name, value in term.kwargs.items()},
        )

    def resolve_termination(self, name: str, index: int, term: TerminationTerm) -> TerminationTermCall:
        return TerminationTermCall(
            function=term.dispatch,
            args=self._resolve_dispatch_args("termination", name, term),
            index=index,
            kwargs={name: self._resolve_term_arg(value) for name, value in term.kwargs.items()},
        )

    def _resolve_dispatch_args(
        self, group: str, name: str, term: RewardTerm | TerminationTerm | ObsTerm
    ) -> tuple[PreparedArg, ...]:
        function = term.dispatch
        parameters = tuple(inspect.signature(function).parameters.values())
        positional_count = len(term.args)
        if (
            len(parameters) != 1 + len(term.args) + len(term.kwargs)
            or any(
                parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for parameter in parameters[: 1 + positional_count]
            )
            or set(parameter.name for parameter in parameters[1 + positional_count :]) != term.kwargs.keys()
            or any(
                parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                for parameter in parameters[1 + positional_count :]
            )
        ):
            raise TypeError(
                f"Manager {group} {name} dispatch must match its positional args "
                f"and keyword parameters {tuple(term.kwargs)}; "
                f"got {tuple(parameter.name for parameter in parameters)}."
            )
        annotations = get_type_hints(function, include_extras=True)
        if annotations.get(parameters[0].name) is not ManagerContext:
            raise TypeError(
                f"Manager {group} {name} dispatch must annotate its first parameter as ManagerContext "
                f"(conventionally named ctx)."
            )
        return tuple(self._resolve_term_arg(value) for index, value in enumerate(term.args))

    # -- argument resolution ---------------------------------------------------

    def _resolve_term_arg(self, value: Any) -> PreparedArg:
        """Resolve one manager term argument into a prepared descriptor.

        Carrier dataclass and tensor/ndarray arguments pass through as
        constants: Dynamo traces their attribute access and tensor ops
        directly. Float-like numpy scalars normalize to Python floats;
        simulator queries resolve to their read-program batched array; every
        other value is a literal constant.
        """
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


class ManagerProgramResolver:
    """Resolve one fixed manager config into executor-neutral metadata."""

    def __init__(self, env: ManagerEnv):
        self._env = env
        self._sim_inputs = _manager_sim_inputs(env.sim_data)
        self._term_resolver = ManagerTermResolver(env._term_query_keys)

    def resolve_reset_program(self, reset_terms: dict[str, ResetTerm]) -> ResolvedResetProgram:
        return ResolvedResetProgram(
            context=self._env._manager_context,
            command_updates=tuple(CommandUpdateHook(key, fn) for key, fn in self._resolve_command_hooks("update")),
            command_reset_hooks=tuple(CommandResetHook(key, fn) for key, fn in self._resolve_command_hooks("reset")),
            sim_reset_terms=self._resolve_resets(reset_terms),
        )

    def build(
        self, observation_groups: dict[str, ObservationGroupEntry], observation_spec: ObservationSpec
    ) -> ResolvedManagerProgram:
        build_started = perf_counter()
        reward_terms = self._env._reward_manager.terms
        termination_terms = self._env.termination_manager.terms
        context = self._env._manager_context
        command_updates = tuple(
            CommandUpdateHook(key, function) for key, function in self._resolve_command_hooks("update")
        )
        command_advances = tuple(
            CommandAdvanceHook(key, function) for key, function in self._resolve_command_hooks("advance")
        )
        command_reset_hooks = tuple(
            CommandResetHook(key, function) for key, function in self._resolve_command_hooks("reset")
        )
        observation_terms, observation_layout = self._resolve_observations(observation_groups)
        reward_calls, reward_layout, _ = self._resolve_rewards(self._env.cfg, reward_terms)
        termination_calls, termination_layout = self._resolve_terminations(termination_terms)
        sim_reset_terms = self._resolve_resets(self._env.sim_reset_terms)
        per_env_metric_layout = tuple(
            MetricFieldLayout(name, index, value.dtype)
            for index, (name, value) in enumerate(self._env.metrics.items())
            if value.shape in {(self._env.num_envs,), (self._env.num_envs, 1)}
        )
        self._validate_observation_spaces(observation_groups, observation_spec)

        layout = ManagerLayout(
            sim_inputs=tuple(
                SimInputLayout(
                    key=key,
                    shape=binding.value.shape[1:],
                    consumers=("ManagerContext.sim",),
                )
                for key, binding in self._sim_inputs.items()
            ),
            actions=tuple(
                ActionTermLayout(
                    name,
                    action_slice,
                    None
                    if self._env.action_actuators[name] is None
                    else tuple(spec.name for spec in self._env.action_actuators[name]),
                )
                for name, action_slice in self._env.action_slices.items()
            ),
            observations=observation_layout,
            rewards=reward_layout,
            terminations=termination_layout,
            metrics=per_env_metric_layout,
        )
        call_count = (
            len(command_updates)
            + len(command_advances)
            + len(command_reset_hooks)
            + sum(len(terms) for terms in observation_terms.values())
            + len(reward_calls)
            + len(termination_calls)
            + len(sim_reset_terms)
        )
        logger.info(
            "Manager startup %s: resolve finished in %.3fs (%d term calls)",
            type(self._env).__name__,
            perf_counter() - build_started,
            call_count,
        )
        return ResolvedManagerProgram(
            sim_data=self._env.sim_data,
            layout=layout,
            context=context,
            command_updates=command_updates,
            rewards=reward_calls,
            terminations=termination_calls,
            command_advances=command_advances,
            command_reset_hooks=command_reset_hooks,
            sim_reset_terms=sim_reset_terms,
            observations=observation_terms,
        )

    # -- resets -------------------------------------------------------------

    def _resolve_resets(self, terms: dict[str, ResetTerm]) -> tuple[ResolvedSimReset, ...]:
        resolved = []
        output_offset = 0
        for index, (name, term) in enumerate(terms.items()):
            writes = term.writes
            outputs = tuple(writes)
            resolved.append(self._resolve_reset(name, term, index, output_offset, outputs, writes))
            output_offset += len(outputs)
        return tuple(resolved)

    def _resolve_reset(
        self,
        name: str,
        term: Any,
        term_index: int,
        output_offset: int,
        fields: tuple[str, ...],
        descriptors: object,
    ) -> ResolvedSimReset:
        function = term.dispatch
        parameters = tuple(inspect.signature(function).parameters.values())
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
                f"Manager simulator reset term {name!r} dispatch must take a ManagerContext parameter, a "
                "torch.Tensor env-ids parameter, a Mapping[str, torch.Tensor] sim-writes parameter, "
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
        sim_writes_annotation = annotations.get(parameters[2].name)
        if get_origin(sim_writes_annotation) is not Mapping or get_args(sim_writes_annotation) != (str, torch.Tensor):
            raise TypeError(
                f"Manager simulator reset term {name!r} dispatch must annotate its third parameter as "
                "Mapping[str, torch.Tensor] (conventionally named sim_writes)."
            )
        dispatcher = function
        args = tuple(self._resolve_term_arg(value) for index, value in enumerate(term.args))
        return ResolvedSimReset(
            SimResetTermCall(
                function=dispatcher,
                args=args,
                kwargs={key: self._resolve_term_arg(value) for key, value in term.kwargs.items()},
            ),
            f"sim_reset_{name}_writes",
            output_offset,
            len(fields),
        )

    # -- layouts ------------------------------------------------------------

    def resolve_manager_context(self) -> ManagerContext:
        actions = {name: term.state for name, term in self._env.action_terms.items()}
        # Sim views enter the context as zero-copy tensor views over the
        # read-program arena: the read program rewrites the arena contents in
        # place, so the pre-built views stay valid for the program's lifetime.
        sim = {key: binding.value for key, binding in self._sim_inputs.items()}
        metrics = dict(self._env.metrics)
        commands = dict(self._env.command_terms)
        value = ManagerContext(
            env_id=self._env.env_ids,
            actions=actions,
            commands=commands,
            metrics=metrics,
            sim=sim,
            dt=float(self._env.cfg.ctrl_dt),
            rand=self._env._random,
            sim_reset_requested=self._env._sim_reset_requested,
            terminated=self._env.termination_manager.terminated,
            reward=self._env._reward_manager.total_reward,
        )
        self._validate_context_leaves(value)
        return value

    def _resolve_command_hooks(self, function_name: str) -> tuple[tuple[str, Callable], ...]:
        """Resolve one hook family over all command terms in declaration order.

        Returns ``(receiver_key, function)`` pairs; the static function
        signature is validated against the command hook contract.
        """
        hooks = []
        for name, command_term in self._env.command_terms.items():
            function = inspect.getattr_static(type(command_term), function_name)
            if isinstance(function, staticmethod):
                function = function.__func__
            self._validate_command_hook(name, function, function_name)
            hooks.append((name, function))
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
                f"{[parameter.name for parameter in argument_parameters]}; read manager and simulator data "
                "from the ManagerContext parameter."
            )

    # -- observations --------------------------------------------------------

    def _resolve_observations(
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
                terms.append(
                    self._term_resolver.resolve_observation(
                        group_name, entry.name, entry.term, postprocessing=entry.postprocessing
                    )
                )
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
        cfg: Any,
        reward_terms: dict[str, RewardTerm],
    ) -> tuple[tuple[RewardTermCall, ...], tuple[ScalarTermLayout, ...], tuple[float, ...]]:
        # Contract: indices follow the reward_terms declaration order, which
        # is also the column order of RewardManager's per-term buffers.
        term_cfgs = cfg.reward_cfgs()
        terms = []
        layout = []
        weights = []
        for index, (name, term) in enumerate(reward_terms.items()):
            terms.append(self._term_resolver.resolve_reward(name, index, term))
            layout.append(ScalarTermLayout(name, index))
            try:
                weights.append(float(term_cfgs[name].weight))
            except (TypeError, ValueError) as error:
                raise TypeError(f"Manager reward term reward.{name} weight must be float-compatible.") from error
        return tuple(terms), tuple(layout), tuple(weights)

    def _resolve_terminations(
        self,
        termination_terms: dict[str, TerminationTerm],
    ) -> tuple[tuple[TerminationTermCall, ...], tuple[ScalarTermLayout, ...]]:
        # Contract: indices follow the termination_terms declaration order,
        # which is also the column order of TerminationManager's term_masks buffer.
        terms = []
        layout = []
        for index, (name, term) in enumerate(termination_terms.items()):
            terms.append(self._term_resolver.resolve_termination(name, index, term))
            layout.append(ScalarTermLayout(name, index))
        return tuple(terms), tuple(layout)

    def _resolve_term_arg(self, value: Any) -> PreparedArg:
        return self._term_resolver._resolve_term_arg(value)

    def _validate_context_leaves(self, value: ManagerContext) -> None:
        """Validate the context tree's leaves once at resolution time.

        Command terms and action states are already
        canonicalized at construction; this walk covers the assembled context
        itself (env id, sim views, metric views) with the same leaf-type
        contract. Nothing is stored: terms hold the live host objects.
        """
        for leaf_path, annotation, leaf_value in iter_leaves(value):
            if leaf_path == ("rand",):
                continue  # The RNG capability owns no numerical term data.
            value_type = leaf_value_type(annotation)
            if value_type is None:
                raise TypeError(
                    f"manager_context KernelData {'.'.join(leaf_path)} expected a tensor, an ndarray, or a numeric "
                    "scalar."
                )
            if value_type in (np.ndarray, torch.Tensor):
                if not isinstance(leaf_value, value_type):
                    raise TypeError(f"manager_context field {'.'.join(leaf_path)!r} must be {value_type.__name__}.")
            elif type(leaf_value) is not value_type:
                raise TypeError(
                    f"manager_context field {'.'.join(leaf_path)!r} must return "
                    f"{value_type.__name__}, got {type(leaf_value).__name__}."
                )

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
