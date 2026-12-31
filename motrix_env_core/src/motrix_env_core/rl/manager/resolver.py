# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Resolve episode terms against the task's existing simulator bindings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import get_type_hints

import torch

from motrix_env_core.manager.parameter_tree import parameter_path
from motrix_env_core.manager.resolver import ManagerLayout, ManagerTermResolver, ResolvedManagerProgram, TermCall
from motrix_env_core.rl.manager.metrics import MetricTerm
from motrix_env_core.rl.manager.rewards import RewardRuntime, RewardTerm, RewardTermCfg
from motrix_env_core.rl.manager.terminations import TerminationTerm


@dataclass(frozen=True)
class ScalarTermLayout:
    name: str
    index: int


@dataclass(frozen=True)
class MetricTermCall(TermCall):
    """One independently configured metric sampled before command advance."""

    name: str


@dataclass(frozen=True)
class TerminationTermCall(TermCall):
    """One condition contributing to the termination or timeout union."""

    time_out: bool = False


@dataclass(frozen=True)
class RLManagerLayout(ManagerLayout):
    rewards: tuple[ScalarTermLayout, ...]
    terminations: tuple[ScalarTermLayout, ...]
    metric_terms: tuple[ScalarTermLayout, ...]

    def dump(self) -> str:
        lines = [super().dump()]
        for name, terms in (
            ("rewards", self.rewards),
            ("terminations", self.terminations),
            ("metric_terms", self.metric_terms),
        ):
            lines.append(f"{name}:")
            lines.extend(f"  [{term.index}] {term.name}" for term in terms)
        return "\n".join(lines)


@dataclass(frozen=True)
class ResolvedRLManagerProgram(ResolvedManagerProgram):
    layout: RLManagerLayout
    rewards: tuple[TermCall, ...]
    terminations: tuple[TerminationTermCall, ...]
    metrics: tuple[MetricTermCall, ...] = ()
    reward_updates: tuple[TermCall, ...] = ()


class RLManagerTermResolver(ManagerTermResolver):
    """Bind episode calls in the same order as their output buffer columns."""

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
                updates.append(self.resolve_reward_dispatch(name, term))
            terms.append(self.resolve_reward(name, term))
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
            terms.append(self.resolve_termination(name, term))
            layout.append(ScalarTermLayout(name, index))
        return tuple(terms), tuple(layout)

    def resolve_episode(
        self,
        program: ResolvedManagerProgram,
        *,
        reward_cfgs: Mapping[str, RewardTermCfg],
        reward_terms: dict[str, RewardTerm],
        termination_terms: dict[str, TerminationTerm],
        metric_terms: dict[str, MetricTerm],
    ) -> ResolvedRLManagerProgram:
        updates, rewards, reward_layout = self._resolve_rewards(reward_cfgs, reward_terms)
        terminations, termination_layout = self._resolve_terminations(termination_terms)
        metrics = tuple(self.resolve_metric(name, term) for name, term in metric_terms.items())
        layout = RLManagerLayout(
            sim_states=program.layout.sim_states,
            actions=program.layout.actions,
            observations=program.layout.observations,
            metric_fields=program.layout.metric_fields,
            rewards=reward_layout,
            terminations=termination_layout,
            metric_terms=tuple(ScalarTermLayout(call.name, index) for index, call in enumerate(metrics)),
        )
        return ResolvedRLManagerProgram(
            layout=layout,
            context=program.context,
            sim_states=program.sim_states,
            command_updates=program.command_updates,
            command_advances=program.command_advances,
            observations=program.observations,
            reward_updates=updates,
            rewards=rewards,
            terminations=terminations,
            metrics=metrics,
        )
