# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Episode state and fused transition evaluation for ManagerBasedRLEnv."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import torch

from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.resolver import TermCall
from motrix_env_core.manager.runtime import ManagerRuntime
from motrix_env_core.manager.terms import BaseTerm
from motrix_env_core.perf import Perf
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.executor import RLManagerKernels, TorchRLManagerExecutor
from motrix_env_core.rl.manager.kernel import EvaluationOutputs
from motrix_env_core.rl.manager.metrics import MetricsManager
from motrix_env_core.rl.manager.resolver import ResolvedRLManagerProgram, RLManagerTermResolver
from motrix_env_core.rl.manager.rewards import RewardManager, RewardRuntime
from motrix_env_core.rl.manager.terminations import TerminationManager
from motrix_env_core.sim import SimDataQuery
from motrix_env_core.sim.backend import RenderConfig

if TYPE_CHECKING:
    from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg


class RLManagerRuntime(ManagerRuntime):
    """Extend shared task construction and binding with episode-only terms."""

    cfg: ManagerBasedRLEnvCfg
    term_resolver: RLManagerTermResolver
    _manager_kernels: RLManagerKernels | None
    _compiled_manager_program: ResolvedRLManagerProgram | None

    def __init__(
        self,
        cfg: ManagerBasedRLEnvCfg,
        num_envs: int,
        backend: str | None,
        seed: int | None,
        *,
        render: RenderConfig,
        perf: Perf,
        common_steps: torch.Tensor,
        sim_failed: torch.Tensor,
        episode_steps: torch.Tensor,
        truncated: torch.Tensor,
        build_extension: Callable[[BuildContext], tuple[SimDataQuery, ...]],
    ) -> None:
        self._episode_steps = episode_steps
        self._truncated = truncated
        super().__init__(
            cfg,
            num_envs,
            backend,
            seed,
            render=render,
            perf=perf,
            common_steps=common_steps,
            sim_failed=sim_failed,
            build_extension=build_extension,
        )

    def _build_managers(self) -> None:
        super()._build_managers()
        cfg = self.cfg
        context = self._build_context()
        self._metrics_manager = MetricsManager(self.num_envs)
        self._metrics_manager.register(self._command_manager.metrics)
        self._reward_manager = RewardManager(cfg.reward_cfgs(), context, self.num_envs)
        self._metrics_manager.build_terms(cfg.metric_cfgs(), context)
        self._termination_manager = TerminationManager(cfg.termination_cfgs(), context)
        self._metrics_manager.reserve(self._termination_manager.terms)
        self._metrics_manager.register(self._termination_manager.metrics)

    def _numerical_terms(self) -> Iterator[tuple[str, BaseTerm]]:
        for group, terms in (
            ("reward", self._reward_manager.terms),
            ("metric", self._metrics_manager.terms),
            ("termination", self._termination_manager.terms),
        ):
            for name, term in terms.items():
                yield f"{group}.{name}", term
        yield from super()._numerical_terms()

    def _make_term_resolver(self) -> RLManagerTermResolver:
        return RLManagerTermResolver(self._term_query_keys, self._resolved_sim_model_params)

    def _make_context(self, common_steps: torch.Tensor, sim_failed: torch.Tensor) -> RLManagerContext:
        return RLManagerContext(
            **self._context_inputs(common_steps, sim_failed, self._metrics_manager.metrics),
            episode_steps=self._episode_steps,
            max_episode_steps=self.cfg.max_episode_steps or 0,
            truncated=self._truncated,
            terminated=self._termination_manager.terminated,
            reward=self._reward_manager.total_reward,
        )

    def _reset_calls(self) -> tuple[TermCall, ...]:
        return tuple(self._event_manager.episode_reset_calls) + tuple(
            TermCall(term.dispatch.reset, ())
            for term in self._reward_manager.terms.values()
            if isinstance(term.dispatch, RewardRuntime)
        )

    def _reset_metrics(self, env_ids: torch.Tensor) -> None:
        self._metrics_manager.reset(env_ids)

    def _init_owned_state(self) -> None:
        super()._init_owned_state()
        self._reward_manager.total_reward.zero_()
        self._reward_manager.weighted_term_rewards.zero_()
        self._termination_manager.terminated.zero_()
        self._termination_manager.term_masks.zero_()

    def _build_manager_kernels(self) -> RLManagerKernels:
        reward_cfgs = self.cfg.reward_cfgs()
        self._compiled_manager_program = self.term_resolver.resolve_episode(
            self._resolve_program(),
            reward_cfgs=reward_cfgs,
            reward_terms=self._reward_manager.terms,
            metric_terms=self._metrics_manager.terms,
            termination_terms=self._termination_manager.terms,
        )
        reward_weights = torch.tensor(
            [float(reward_cfgs[term.name].weight) for term in self._compiled_manager_program.layout.rewards],
            dtype=torch.float32,
        )
        self._torch_executor = TorchRLManagerExecutor(
            self._compiled_manager_program,
            reward_weights=reward_weights,
            action_manager=self._action_manager,
            event_manager=self._event_manager,
            observation_manager=self._observation_manager,
            metrics_manager=self._metrics_manager,
        )
        self._kernel_buffers = self._make_kernel_buffers()
        self._metrics = self._make_metrics_view()
        return self._torch_executor.kernels()

    def evaluate(self, truncated: torch.Tensor) -> None:
        """Run the fused RL kernel, borrowing the frontend's truncation buffer."""
        assert self._manager_kernels is not None
        assert self._kernel_buffers is not None
        self._manager_kernels.evaluate_kernel(
            self._manager_kernels.reward_weights,
            self._kernel_buffers,
            EvaluationOutputs(
                reward=self._reward_manager.total_reward,
                terminated=self._termination_manager.terminated,
                truncated=truncated,
            ),
        )

    def _make_kernel_buffers(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Per-term buffers were allocated by the managers in declaration
        # order at construction; the resolver's layout indices follow the
        # same order.
        return self._reward_manager.weighted_term_rewards, self._termination_manager.term_masks

    def _make_metrics_view(self) -> dict[str, Any]:
        """Assemble the persistent live metrics view for the current state.

        Values are views into the kernel reward/termination buffers and the
        term-owned CPU tensor arrays, so kernels write them in place every
        step and nothing needs rebuilding per transition. Host-side writers
        may add batch-level scalar entries (e.g. sampler statistics at reset
        time). Consumers retain values across steps through
        ``ArrayEnvState.process_metrics()``.
        """
        assert self._compiled_manager_program is not None
        termination_masks = self._termination_manager.term_masks
        metrics = {
            term.name: termination_masks[:, term.index] for term in self._compiled_manager_program.layout.terminations
        }
        # Single-column term metrics export as ``(N,)`` per-env vectors.
        metrics.update(
            {
                name: (value[:, 0] if value.ndim == 2 and value.shape[1] == 1 else value)
                for name, value in self._metrics_manager.metrics.items()
            }
        )
        return metrics
