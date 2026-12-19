# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.functional import bind_functional_params
from motrix_env_core.manager.terms import BaseTerm, canonicalize_term_args, canonicalize_term_kwargs


def time_out(ctx: ManagerContext) -> torch.Tensor:
    """Flag the transition reaching the episode limit, before ArrayEnv increments its clock."""
    if not ctx.max_episode_steps:
        return torch.zeros_like(ctx.episode_steps, dtype=torch.bool)
    return ctx.episode_steps >= ctx.max_episode_steps - 1


@dataclass(slots=True, init=False)
class TerminationTerm(BaseTerm):
    """Termination dispatch invocation with manager-allocated metric names."""

    metric_names: tuple[str, ...]
    time_out: bool

    def __init__(
        self,
        dispatch: Callable[..., torch.Tensor],
        *args: Any,
        metric_names: tuple[str, ...] = (),
        time_out: bool = False,
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.time_out = time_out
        self.metric_names = tuple(metric_names)
        BaseTerm.__init__(self, dispatch, *args, kwargs=kwargs)

    def __post_init__(self) -> None:
        BaseTerm.__post_init__(self)
        if any(not isinstance(name, str) or not name for name in self.metric_names):
            raise TypeError("Termination metric names must be non-empty strings.")
        if len(set(self.metric_names)) != len(self.metric_names):
            raise ValueError("Termination metric names must be unique.")


@configclass(kw_only=True)
class TerminationTermCfg(abc.ABC):
    """Configuration that creates one environment-local termination term."""

    time_out: bool = False
    """Route this condition to truncated rather than terminated."""

    @abc.abstractmethod
    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        """Assemble the runtime term dispatched by the torch executor."""


@configclass(kw_only=True)
class FuncTerminationCfg(TerminationTermCfg):
    """Declare a batched termination function called as ``func(ctx, **params)``."""

    func: Callable[..., torch.Tensor]
    params: dict[str, Any] = field(default_factory=dict)
    metric_names: tuple[str, ...] = ()

    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(
            self.func,
            metric_names=self.metric_names,
            kwargs=bind_functional_params(self.func, self.params),
        )


@configclass
class ManagerTerminationsCfg:
    """Typed declaration group for one environment's termination terms."""

    def to_dict(self) -> dict[str, TerminationTermCfg]:
        """Return termination configs keyed by their declaration names."""
        return manager_group_to_dict(self, ManagerTerminationsCfg, TerminationTermCfg, label="termination")


class TerminationManager:
    """Create and own configured termination terms."""

    def __init__(self, cfg: dict[str, TerminationTermCfg], context: BuildContext) -> None:
        self._terms: dict[str, TerminationTerm] = {}
        self.terminated = torch.zeros(context.num_envs, dtype=torch.bool)
        self.metrics: dict[str, torch.Tensor] = {}
        self._initialize(cfg, context)
        # Per-term columns follow declaration order; the manager program
        # resolver assigns ``term.index`` by the same order (contract, not
        # coincidence), keeping kernel column writes aligned with views.
        self.term_masks = torch.empty((context.num_envs, len(self._terms)), dtype=torch.bool)

    def _initialize(self, cfg: dict[str, TerminationTermCfg], context: BuildContext) -> None:
        for name, term_cfg in cfg.items():
            try:
                created = term_cfg(context)
            except (TypeError, ValueError) as error:
                raise type(error)(f"Manager term termination.{name}: {error}") from error
            if not isinstance(created, TerminationTerm):
                raise TypeError(
                    f"Manager termination {name} __call__() must return TerminationTerm, got {type(created).__name__}."
                )
            canonical_args = canonicalize_term_args(created.args, context=f"Manager term termination.{name}")
            for metric_name in created.metric_names:
                if metric_name in self.metrics:
                    raise ValueError(f"Duplicate per-environment metric name: {metric_name!r}")
                self.metrics[metric_name] = torch.empty((context.num_envs, 1), dtype=torch.float32)
            self._terms[name] = TerminationTerm(
                created.dispatch,
                *canonical_args,
                metric_names=created.metric_names,
                time_out=term_cfg.time_out,
                kwargs=canonicalize_term_kwargs(created.kwargs, context=f"Manager term termination.{name}"),
            )

    @property
    def terms(self) -> dict[str, TerminationTerm]:
        return self._terms
