# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Generic Torch executor for resolved Manager programs.

The runtime consumes the metadata produced by the manager resolver (read
plan, layout, the live :class:`ManagerContext` host instance, and per-term
typed call records) and executes the manager term schedule — command
``update`` hooks, terminations, rewards, metrics, command ``advance`` hooks for
evaluate; per-group observation terms for observe — with one batched
tensor call per term. ResetManager owns command reset hooks and simulator
reset terms. The pre-physics stage fuses action-term processing and step-event
dispatch into one compiled graph; the environment submits the merged writes
at the physics-step boundary.
Terms receive the real host objects: Dynamo traces dataclass
attribute access, fixed-key ``dict`` lookups, and term-state methods directly,
guarding on object identity.

By default each kernel schedule is additionally fused with ``torch.compile``
into a compiled closure over the captured persistent tensors (one fused
graph per kernel instead of one eager dispatch per tensor op). The eager
schedule remains available as a debugging fallback
(``TorchManagerExecutor(program, ..., compile=False)``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from motrix_env_core.array.env import EnvObs
from motrix_env_core.manager.compilation import apply_default_thread_cap, compile_options
from motrix_env_core.manager.kernel import EvaluationOutputs
from motrix_env_core.manager.observations import ObservationRows
from motrix_env_core.manager.resolver import (
    CommandAdvanceHook,
    CommandUpdateHook,
    MetricTermCall,
    ObservationTermCall,
    RewardTermCall,
    TerminationTermCall,
)

if TYPE_CHECKING:
    from motrix_env_core.manager.actions import ActionManager
    from motrix_env_core.manager.events import EventManager
    from motrix_env_core.manager.metrics import MetricsManager
    from motrix_env_core.manager.observations import ObservationManager
    from motrix_env_core.manager.resolver import ResolvedManagerProgram


@dataclass(frozen=True)
class ManagerKernels:
    """Manager lifecycle kernel entry points and runtime reward weights."""

    evaluate_kernel: Callable[[torch.Tensor, tuple[torch.Tensor, ...], EvaluationOutputs], None]
    observe_kernel: Callable[[EnvObs], None]
    reward_weights: torch.Tensor
    prephysics_kernel: Callable[[torch.Tensor], None]
    publish_observation_kernel: Callable[[EnvObs, torch.Tensor], None]
    observe_rows_kernel: Callable[[torch.Tensor], ObservationRows] | None = None


_K = TypeVar("_K")


class CompiledKernels:
    """Memo of compiled kernels keyed by kind and captured-tensor identity.

    A compiled kernel is bound to the specific tensor objects it captured at
    build time, so the cache key includes the identity (``id``) of the
    captured buffer tuple alongside the kernel kind. Entries are created
    lazily on first call and stay valid as long as the caller keeps passing
    the same buffer objects; a rebuilt buffer tuple misses the cache and
    compiles a fresh graph bound to the new tensors.
    """

    def __init__(self) -> None:
        self._kernels: dict[Any, _K] = {}

    def get_or_build(self, key: Any, build: Callable[[], _K]) -> _K:
        """Return the cached kernel for ``key``, compiling it on first use."""
        kernel = self._kernels.get(key)
        if kernel is None:
            kernel = build()
            self._kernels[key] = kernel
        return kernel


class TorchManagerExecutor:
    """Execute one resolved manager program with batched Torch kernels.

    ``compile`` traces numerical work and default Torch random draws over
    persistent tensors. ``compile=False`` keeps the per-term eager schedule
    for debugging.
    """

    def __init__(
        self,
        program: ResolvedManagerProgram,
        *,
        reward_weights: torch.Tensor,
        action_manager: ActionManager,
        event_manager: EventManager | None,
        observation_manager: ObservationManager,
        metrics_manager: MetricsManager | None = None,
        compile: bool = True,
    ) -> None:
        self.program = program
        self.layout = program.layout
        self.compile_enabled = compile
        self.ctx = program.context
        self.sim_states = program.sim_states
        self._action_manager = action_manager
        self._event_manager = event_manager
        self._observation_manager = observation_manager
        self._metrics_manager = metrics_manager
        apply_default_thread_cap(self.ctx.env_id.numel())

        # Typed call sequences encode the execution contract structurally:
        # evaluate follows the fixed phase order command update hooks ->
        # terminations -> rewards -> metrics -> command advance hooks. Terminations write
        # the union back before rewards run, so reward terms read the current
        # transition's ctx.terminated; rewards and terminations both read
        # pre-advance command state; each phase keeps its declaration order
        # and reward/termination indices match
        # ``layout.rewards``/``layout.terminations``.
        self.command_updates: tuple[CommandUpdateHook, ...] = program.command_updates
        self.rewards: tuple[RewardTermCall, ...] = program.rewards
        self.metrics: tuple[MetricTermCall, ...] = program.metrics
        self.terminations: tuple[TerminationTermCall, ...] = program.terminations
        self.command_advances: tuple[CommandAdvanceHook, ...] = program.command_advances
        self.observations: dict[str, tuple[ObservationTermCall, ...]] = program.observations
        self.reward_weights = reward_weights

        self._compiled_kernels = CompiledKernels()

    # -- kernel API ---------------------------------------------------------

    def kernels(self) -> ManagerKernels:
        return ManagerKernels(
            evaluate_kernel=self.evaluate,
            observe_kernel=self.observe,
            reward_weights=self.reward_weights,
            prephysics_kernel=self.prephysics,
            publish_observation_kernel=self.publish_observation,
            observe_rows_kernel=self._build_observe_rows(),
        )

    def prephysics(self, actions: torch.Tensor) -> None:
        """Fill action and step-event buffers in one fused computation.

        The graph traces the action-term ring push, control map, and every
        step-event dispatch over the full batch (static shapes, no dynamic
        lane count). The environment submits the buffers in physics_step.
        """
        kernel = self._compiled_kernels.get_or_build("prephysics", self._build_compiled_prephysics)
        kernel(actions)

    def _build_compiled_prephysics(self) -> Callable[[torch.Tensor], None]:
        ctx = self.ctx
        sim_states = self.sim_states
        action_manager = self._action_manager
        event_manager = self._event_manager

        def compute(actions: torch.Tensor) -> None:
            action_manager.process_actions(actions)
            if event_manager is not None:
                event_manager.apply_step(ctx, sim_states=sim_states)

        if self.compile_enabled:
            compute = torch.compile(compute, dynamic=False, options=compile_options())

        return compute

    def evaluate(
        self,
        reward_weights: torch.Tensor,
        buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        evaluation_outputs: EvaluationOutputs,
    ) -> None:
        kernel = self._compiled_kernels.get_or_build(
            ("evaluate", id(buffers), id(reward_weights)),
            lambda: self._build_compiled_evaluate(reward_weights, buffers),
        )
        kernel(*evaluation_outputs)

    def observe(self, outputs: EnvObs) -> None:
        kernel = self._compiled_kernels.get_or_build("observe", self._build_compiled_observe)
        kernel(outputs, None)

    def publish_observation(self, outputs: EnvObs, reset_mask: torch.Tensor) -> None:
        kernel = self._compiled_kernels.get_or_build(
            "publish_observation", lambda: self._build_compiled_observe(publish=True)
        )
        kernel(outputs, reset_mask)

    def _build_observe_rows(self) -> Callable[[torch.Tensor], ObservationRows] | None:
        ctx = self.ctx
        if not ctx._can_slice_observation_rows():
            return None
        groups = self._observation_manager.groups
        sim_states = self.sim_states
        num_envs = ctx.env_id.numel()
        plan = tuple(
            (
                name,
                tuple(
                    (
                        term,
                        not (
                            any(arg.has_ambiguous_tensor(num_envs) for arg in term.call.args)
                            or any(arg.has_ambiguous_tensor(num_envs) for arg in term.call.kwargs.values())
                        ),
                    )
                    for term in group.terms
                ),
            )
            for name, group in groups.items()
        )
        if not any(sparse_eligible for _, terms in plan for _, sparse_eligible in terms):
            return None

        def observe_rows(env_ids: torch.Tensor) -> ObservationRows:
            rows = ctx._observation_rows(env_ids)
            result = {}
            for name, terms in plan:
                values = []
                for term, sparse_eligible in terms:
                    if sparse_eligible:
                        raw = term.call.invoke(rows, sim_states=sim_states, env_ids=env_ids)
                    else:
                        raw = term.call.invoke(ctx, sim_states=sim_states)[env_ids]
                    shape = (env_ids.numel(), term.size)
                    if raw.shape != shape:
                        raise ValueError(f"Observation {name}.{term.name} must return a Tensor of shape {shape}.")
                    value = raw.to(device=env_ids.device, dtype=torch.float32, copy=True)
                    term.call.postprocessing.apply(rows, value)
                    values.append(value)
                result[name] = tuple(values)
            return result

        if self.compile_enabled:
            return torch.compile(observe_rows, dynamic=True, options=compile_options())
        return observe_rows

    def _build_compiled_evaluate(
        self,
        reward_weights: torch.Tensor,
        buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
        ctx = self.ctx
        sim_states = self.sim_states
        weights = reward_weights
        raw_terms = buffers[0]
        weighted_terms = buffers[1]
        termination_masks = buffers[2]
        dt = ctx.dt
        update_hooks = self.command_updates
        advance_hooks = self.command_advances
        reward_plan = self.rewards
        termination_plan = self.terminations
        metric_plan = self.metrics
        metrics_manager = self._metrics_manager

        def kernel(reward_view: torch.Tensor, terminated_view: torch.Tensor, truncated_view: torch.Tensor) -> None:
            for hook in update_hooks:
                hook.invoke(ctx)
            terminated = torch.zeros_like(terminated_view)
            truncated = torch.zeros_like(truncated_view)
            for term in termination_plan:
                mask = term.invoke(ctx, sim_states=sim_states).to(torch.bool)
                termination_masks[:, term.index] = mask
                if term.time_out:
                    truncated.logical_or_(mask)
                else:
                    terminated.logical_or_(mask)
            # Publish both unions together so no condition sees a partial result.
            terminated_view.copy_(terminated)
            truncated_view.copy_(truncated)
            total = None
            for term in reward_plan:
                value = term.invoke(ctx, sim_states=sim_states).to(torch.float32)
                weighted = value * weights[term.index] * dt
                raw_terms[:, term.index] = value
                weighted_terms[:, term.index] = weighted
                total = weighted if total is None else total + weighted
            reward_view.copy_(total if total is not None else torch.zeros_like(reward_view))
            if metrics_manager is not None:
                for term in metric_plan:
                    metrics_manager.accumulate(term.name, term.invoke(ctx, sim_states=sim_states))
            for hook in advance_hooks:
                receiver = ctx.commands[hook.receiver_key]
                hook.function(receiver, ctx)

        if self.compile_enabled:
            return torch.compile(kernel, dynamic=False, options=compile_options())
        return kernel

    def _build_compiled_observe(self, *, publish: bool = False) -> Callable[[EnvObs, torch.Tensor | None], None]:
        ctx = self.ctx
        sim_states = self.sim_states
        # Each term writes a private contiguous buffer; a single fused
        # ``cat + copy`` assembles the group output. Writing through strided
        # slice views of the group buffer forces per-term unfusable store
        # regions in the generated code (aliased memory), which multiplies
        # the OpenMP fork/join cost of the fused kernel.
        num_envs = ctx.env_id.numel()
        term_bufs = {
            group_name: tuple(
                torch.empty(num_envs, term.output_slice.stop - term.output_slice.start, dtype=torch.float32)
                for term in group.terms
            )
            for group_name, group in self.layout.observations.items()
        }
        per_term_plan = tuple(
            (
                group_name,
                tuple((call, buf) for call, buf in zip(self.observations[group_name], bufs, strict=True)),
            )
            for group_name, bufs in term_bufs.items()
        )

        # One compiled graph per observation group: smaller generated kernels
        # keep their code hot through the interleaved physics/evaluate passes,
        # which measurably beats a single fused graph on many-core hosts.

        def make_group_kernel(
            name: str,
            entries: tuple[tuple[ObservationTermCall, torch.Tensor], ...],
            clear_reset: bool,
        ) -> Callable[[torch.Tensor, torch.Tensor | None], None]:
            if publish:
                publisher = self._observation_manager.group_publisher(name)

                def group_kernel(target: torch.Tensor, reset_mask: torch.Tensor) -> None:
                    for call, buf in entries:
                        call.observe(ctx, buf, sim_states=sim_states)
                    publisher(tuple(buf for _call, buf in entries), target, reset_mask)
                    # All groups consume the same episode mask before the last
                    # graph clears it; clearing here avoids an eager tensor op.
                    if clear_reset:
                        reset_mask.fill_(False)

            else:

                def group_kernel(target: torch.Tensor, reset_mask: None) -> None:
                    for call, buf in entries:
                        call.observe(ctx, buf, sim_states=sim_states)
                    values = tuple(buf for _call, buf in entries)
                    target.copy_(values[0] if len(values) == 1 else torch.cat(values, dim=1))

            if self.compile_enabled:
                return torch.compile(group_kernel, dynamic=False, options=compile_options())
            return group_kernel

        group_kernels = {
            name: make_group_kernel(name, entries, index == len(per_term_plan) - 1)
            for index, (name, entries) in enumerate(per_term_plan)
        }

        def kernel(outputs: EnvObs, reset_mask: torch.Tensor | None) -> None:
            for name, group_kernel in group_kernels.items():
                group_kernel(outputs[name], reset_mask)

        return kernel


__all__ = ["TorchManagerExecutor", "ManagerKernels"]
