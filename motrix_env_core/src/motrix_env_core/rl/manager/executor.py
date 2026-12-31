# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Fused RL transition evaluation between command update and advance."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from motrix_env_core.manager.compilation import compile_options
from motrix_env_core.manager.executor import ManagerKernels, TorchManagerExecutor
from motrix_env_core.rl.manager.kernel import EvaluationOutputs
from motrix_env_core.rl.manager.metrics import MetricsManager
from motrix_env_core.rl.manager.resolver import ResolvedRLManagerProgram

if TYPE_CHECKING:
    from motrix_env_core.manager.actions import ActionManager
    from motrix_env_core.manager.events import EventManager
    from motrix_env_core.manager.observations import ObservationManager


@dataclass(frozen=True)
class RLManagerKernels(ManagerKernels):
    evaluate_kernel: Callable[[torch.Tensor, tuple[torch.Tensor, torch.Tensor], EvaluationOutputs], None]
    reward_weights: torch.Tensor


class TorchRLManagerExecutor(TorchManagerExecutor):
    program: ResolvedRLManagerProgram

    def __init__(
        self,
        program: ResolvedRLManagerProgram,
        *,
        reward_weights: torch.Tensor,
        action_manager: ActionManager,
        event_manager: EventManager,
        observation_manager: ObservationManager,
        metrics_manager: MetricsManager | None = None,
        compile: bool = True,
    ) -> None:
        super().__init__(
            program,
            action_manager=action_manager,
            event_manager=event_manager,
            observation_manager=observation_manager,
            compile=compile,
        )
        self._metrics_manager = metrics_manager
        self.reward_weights = reward_weights

    def kernels(self) -> RLManagerKernels:
        return RLManagerKernels(
            evaluate_kernel=self.evaluate,
            observe_kernel=self.observe,
            reward_weights=self.reward_weights,
            prephysics_kernel=self.prephysics,
        )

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
        reward_plan = self.program.rewards
        termination_plan = self.program.terminations
        metric_plan = self.program.metrics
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
