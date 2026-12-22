# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Generic Torch executor for resolved Manager programs.

The runtime consumes the metadata produced by the manager resolver (read
plan, layout, the live :class:`ManagerContext` host instance, and per-term
typed call records) and executes the manager term schedule — post-physics events, command
``update`` hooks, terminations, rewards, metrics, command ``advance`` hooks for
evaluate; per-group observation terms for observe — with one batched
tensor call per term. ResetManager owns episode events, command reset hooks and simulator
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
from motrix_env_core.manager.resolver import (
    CommandAdvanceHook,
    CommandUpdateHook,
    MetricTermCall,
    ObservationTermCall,
    TermCall,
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

    evaluate_kernel: Callable[[torch.Tensor, tuple[torch.Tensor, torch.Tensor], EvaluationOutputs], None]
    observe_kernel: Callable[[EnvObs, torch.Tensor], None]
    reset_observation_kernel: Callable[[torch.Tensor], EnvObs]
    reward_weights: torch.Tensor
    prephysics_kernel: Callable[[torch.Tensor], None]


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
        event_manager: EventManager,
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
        # evaluate follows the fixed phase order post-physics events -> command update hooks ->
        # terminations -> reward updates -> rewards -> metrics -> command advance hooks. Terminations write
        # the union back before rewards run, so reward terms read the current
        # transition's ctx.terminated; rewards and terminations both read
        # pre-advance command state; each phase keeps its declaration order
        # and reward/termination indices match
        # ``layout.rewards``/``layout.terminations``.
        self.command_updates: tuple[CommandUpdateHook, ...] = program.command_updates
        self.rewards: tuple[TermCall, ...] = program.rewards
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
            reset_observation_kernel=self.sample_reset,
            reward_weights=self.reward_weights,
            prephysics_kernel=self.prephysics,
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
            action_manager.process_actions(ctx, actions)
            event_manager.apply_step(ctx, sim_states=sim_states)

        if self.compile_enabled:
            compute = torch.compile(compute, dynamic=False, options=compile_options())

        return compute

    def evaluate(
        self,
        reward_weights: torch.Tensor,
        buffers: tuple[torch.Tensor, torch.Tensor],
        evaluation_outputs: EvaluationOutputs,
    ) -> None:
        kernel = self._compiled_kernels.get_or_build(
            ("evaluate", id(buffers), id(reward_weights)),
            lambda: self._build_compiled_evaluate(reward_weights, buffers),
        )
        kernel(*evaluation_outputs)

    def observe(self, outputs: EnvObs, reset_mask: torch.Tensor) -> None:
        kernel = self._compiled_kernels.get_or_build("observe", self._build_compiled_observe)
        kernel(outputs, reset_mask)

    def sample_reset(self, ids: torch.Tensor) -> EnvObs:
        kernel = self._compiled_kernels.get_or_build("reset_observation", self._build_reset_observation)
        ids = ids.detach()
        if self.compile_enabled:
            torch._dynamo.maybe_mark_dynamic(ids, 0)
        return kernel(ids)

    def _build_reset_observation(self) -> Callable[[torch.Tensor], EnvObs]:
        ctx, sim_states, plan = self.ctx, self.sim_states, self.observations

        def kernel(ids: torch.Tensor) -> EnvObs:
            frames = {}
            for name, calls in plan.items():
                values = []
                for call in calls:
                    sample = call.sample(ctx, ids, sim_states=sim_states)
                    value = sample.to(dtype=torch.float32, copy=True)
                    call.postprocessing.apply(ctx, value)
                    values.append(value)
                frames[name] = torch.cat(values, dim=1)
            return EnvObs(frames)

        if self.compile_enabled:
            return torch.compile(kernel, dynamic=True, options=compile_options())
        return kernel

    def _build_compiled_evaluate(
        self,
        reward_weights: torch.Tensor,
        buffers: tuple[torch.Tensor, torch.Tensor],
    ) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
        ctx = self.ctx
        sim_states = self.sim_states
        weights = reward_weights
        weighted_terms, termination_masks = buffers
        dt = ctx.dt
        post_physics_calls = tuple(self._event_manager.post_physics_calls)
        update_hooks = self.command_updates
        advance_hooks = self.command_advances
        reward_updates = self.program.reward_updates
        reward_plan = self.rewards
        termination_plan = self.terminations
        metric_plan = self.metrics
        metrics_manager = self._metrics_manager

        def kernel(
            reward_view: torch.Tensor,
            terminated_view: torch.Tensor,
            truncated_view: torch.Tensor,
        ) -> None:
            for call in post_physics_calls:
                call.invoke(ctx, ctx.env_id, sim_states=sim_states)
            for hook in update_hooks:
                hook.invoke(ctx)
            terminated = torch.zeros_like(terminated_view)
            truncated = torch.zeros_like(truncated_view)
            for index, term in enumerate(termination_plan):
                mask = term.invoke(ctx, sim_states=sim_states).to(torch.bool)
                termination_masks[:, index] = mask
                if term.time_out:
                    truncated.logical_or_(mask)
                else:
                    terminated.logical_or_(mask)
            # Publish both unions together so no condition sees a partial result.
            terminated_view.copy_(terminated)
            truncated_view.copy_(truncated)
            for update in reward_updates:
                update.invoke(ctx, sim_states=sim_states)
            total = None
            for index, term in enumerate(reward_plan):
                value = term.invoke(ctx, sim_states=sim_states).to(torch.float32)
                weighted = value * weights[index] * dt
                weighted_terms[:, index] = weighted
                total = weighted if total is None else total + weighted
            # Metrics and command.advance consume ctx.reward before auto-reset.
            if total is None:
                reward_view.zero_()
            else:
                reward_view.copy_(total.masked_fill(ctx.sim_failed, 0.0))
            if metrics_manager is not None:
                for term in metric_plan:
                    metrics_manager.accumulate(term.name, term.invoke(ctx, sim_states=sim_states))
            for hook in advance_hooks:
                receiver = ctx.commands[hook.receiver_key]
                hook.function(receiver, ctx)

        if self.compile_enabled:
            return torch.compile(kernel, dynamic=False, options=compile_options())
        return kernel

    def _build_compiled_observe(self) -> Callable[[EnvObs, torch.Tensor], None]:
        ctx = self.ctx
        sim_states = self.sim_states
        # Each term writes a private contiguous buffer; a single fused
        # ``cat + copy`` assembles the group output. Writing through strided
        # slice views of the group buffer forces per-term unfusable store
        # regions in the generated code (aliased memory), which multiplies
        # the OpenMP fork/join cost of the fused kernel.
        num_envs = ctx.env_id.numel()

        def make_group_kernel(name: str, clear_reset: bool) -> Callable[[torch.Tensor, torch.Tensor], None]:
            # Lazy compilation may start inside inference_mode and later run outside it.
            with torch.inference_mode(False):
                entries = tuple(
                    (term.call, torch.empty(num_envs, term.size, dtype=torch.float32))
                    for term in self._observation_manager.groups[name].terms
                )
            publisher = self._observation_manager.group_publisher(name)

            def group_kernel(target: torch.Tensor, reset_mask: torch.Tensor) -> None:
                for call, buf in entries:
                    call.observe(ctx, buf, sim_states=sim_states)
                publisher(tuple(buf for _, buf in entries), target, reset_mask)
                # Every group must see the same reset rows before clearing the mask.
                if clear_reset:
                    reset_mask.fill_(False)

            if self.compile_enabled:
                return torch.compile(group_kernel, dynamic=False, options=compile_options())
            return group_kernel

        group_kernels = {
            name: make_group_kernel(name, index == len(self.observations) - 1)
            for index, name in enumerate(self.observations)
        }

        def kernel(outputs: EnvObs, reset_mask: torch.Tensor) -> None:
            for name, group_kernel in group_kernels.items():
                group_kernel(outputs[name], reset_mask)

        return kernel


__all__ = ["TorchManagerExecutor", "ManagerKernels"]
