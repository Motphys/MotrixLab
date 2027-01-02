# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, get_type_hints

import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.functional import bind_functional_params
from motrix_env_core.manager.kernel_data import validate_kernel_data
from motrix_env_core.manager.terms import BaseTerm, canonicalize_term_args, canonicalize_term_kwargs
from motrix_env_core.rl.manager.context import RLManagerContext


@dataclass(frozen=True)
class RewardRuntime(abc.ABC):
    """Private per-reward kernel data, constructed once by a RewardTermCfg.

    Implement as a frozen dataclass and update owned tensors in place. Only
    update receives the term's declared inputs. Other terms must not depend
    on this private state; use shared data for cross-term dependencies.
    """

    @abc.abstractmethod
    def update(self, ctx: ManagerContext, *args: Any, **kwargs: Any) -> None:
        """Advance once after termination evaluation, even at zero weight."""

    @abc.abstractmethod
    def compute(self, ctx: ManagerContext) -> torch.Tensor:
        """Read the updated state and return an unweighted (N,) reward without mutation."""

    @abc.abstractmethod
    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        """Reset episode rows, including initialization but not simulator-only resets."""


@dataclass(slots=True, init=False)
class RewardTerm(BaseTerm[Callable[..., torch.Tensor] | RewardRuntime]):
    """Bind arguments to a reward function or a private runtime's update method."""

    def __post_init__(self) -> None:
        if not isinstance(self.dispatch, RewardRuntime):
            BaseTerm.__post_init__(self)


@configclass(kw_only=True)
class RewardTermCfg(abc.ABC):
    weight: float

    @abc.abstractmethod
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        """Assemble the runtime term dispatched by the torch executor."""


@configclass(kw_only=True)
class FuncRewardCfg(RewardTermCfg):
    """Declare ``func(ctx, **params)`` without a custom config factory."""

    func: Callable[..., torch.Tensor]
    params: dict[str, Any] = field(default_factory=dict)

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(self.func, kwargs=bind_functional_params(self.func, self.params))


@configclass
class ManagerRewardsCfg:
    """Typed declaration group for one environment's reward terms."""

    def to_dict(self) -> dict[str, RewardTermCfg]:
        """Return reward configs keyed by their declaration names."""
        return manager_group_to_dict(self, ManagerRewardsCfg, RewardTermCfg, label="reward")


def _validate_runtime(name: str, runtime: RewardRuntime) -> None:
    context = f"Manager reward {name!r}"
    validate_kernel_data(runtime, context=context)
    # Update's input tree is checked by the same resolver as functional rewards.
    for hook, expected in ((runtime.compute, (ManagerContext,)), (runtime.reset, (ManagerContext, torch.Tensor))):
        params = tuple(inspect.signature(hook).parameters.values())
        hints = get_type_hints(hook, include_extras=True)
        if tuple(hints.get(p.name) for p in params) not in (expected, (RLManagerContext, *expected[1:])) or any(
            p.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) for p in params
        ):
            raise TypeError(f"{context} {hook.__name__} must take annotated positional parameters {expected}.")
    if get_type_hints(runtime.compute).get("return") is not torch.Tensor:
        raise TypeError(f"{context} compute must annotate its return as torch.Tensor.")


def create_reward_terms(cfg: dict[str, RewardTermCfg], ctx: BuildContext) -> dict[str, RewardTerm]:
    terms = {}
    for name, term_cfg in cfg.items():
        try:
            created = term_cfg(ctx)
        except (TypeError, ValueError) as error:
            raise type(error)(f"Manager term reward.{name}: {error}") from error
        if not isinstance(created, RewardTerm):
            raise TypeError(f"Manager reward {name} __call__() must return RewardTerm, got {type(created).__name__}.")
        if isinstance(created.dispatch, RewardRuntime):
            _validate_runtime(name, created.dispatch)
        terms[name] = RewardTerm(
            created.dispatch,
            *canonicalize_term_args(created.args, context=f"Manager term reward.{name}"),
            kwargs=canonicalize_term_kwargs(created.kwargs, context=f"Manager term reward.{name}"),
        )
    return terms


class RewardManager:
    """Build reward terms and own their evaluate-kernel output buffers.

    The evaluate kernel writes weighted contributions in declaration order.
    Published per-term views borrow the corresponding columns.
    """

    def __init__(self, cfgs: dict[str, RewardTermCfg], context: BuildContext, num_envs: int) -> None:
        self.terms = create_reward_terms(cfgs, context)
        self.total_reward = torch.zeros(num_envs, dtype=torch.float32)
        self.weighted_term_rewards = torch.empty((num_envs, len(self.terms)), dtype=torch.float32)
        self.reward_terms = {name: self.weighted_term_rewards[:, index] for index, name in enumerate(self.terms)}

    def clear_failed_rewards(self, failed: torch.Tensor) -> None:
        """Clear failed rows in place to preserve the published reward column views."""
        self.total_reward.masked_fill_(failed, 0.0)
        self.weighted_term_rewards.masked_fill_(failed[:, None], 0.0)


__all__ = [
    "FuncRewardCfg",
    "ManagerRewardsCfg",
    "RewardRuntime",
    "RewardTerm",
    "RewardTermCfg",
    "RewardManager",
    "create_reward_terms",
]
