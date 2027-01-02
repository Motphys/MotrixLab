# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.functional import bind_functional_params
from motrix_env_core.manager.terms import BaseTerm, canonicalize_term_args, canonicalize_term_kwargs
from motrix_env_core.rl.metrics import EpisodeMetricBatch

if TYPE_CHECKING:
    from motrix_env_core.manager.context import BuildContext


@dataclass(slots=True, init=False)
class MetricTerm(BaseTerm[Callable[..., torch.Tensor]]):
    """Pure per-step metric dispatch and its static canonicalized arguments."""


@configclass(kw_only=True)
class MetricTermCfg(abc.ABC):
    """Declare a per-environment metric and its within-episode reduction.

    Unlike rewards, metric samples have neither a weight nor a dt factor.
    """

    reduce: Literal["mean", "sum", "last", "max"] = "mean"

    @abc.abstractmethod
    def __call__(self, ctx: BuildContext) -> MetricTerm:
        """Assemble the pure function invoked once per environment step."""


@configclass(kw_only=True)
class FuncMetricCfg(MetricTermCfg):
    """Declare ``func(ctx, **params) -> Tensor`` with shape ``(num_envs,)``.

    Query and ModelQuery parameters follow the same binding contract as
    functional reward terms. The shared program resolver binds those inputs;
    metric evaluation never refreshes simulator reads implicitly.
    """

    func: Callable[..., torch.Tensor]
    params: dict[str, Any] = field(default_factory=dict)

    def __call__(self, ctx: BuildContext) -> MetricTerm:
        return MetricTerm(self.func, kwargs=bind_functional_params(self.func, self.params))


class MetricsManager:
    """Own ongoing episode reductions and this boundary's completed samples.

    The executor invokes each term after rewards and before command advance,
    then calls :meth:`accumulate` with its full-batch sample. Only real episode
    resets call :meth:`reset`; simulator-only resets leave this state intact.
    ``metrics`` owns term exports and fixed ``step/<name>`` gauge buffers.
    ``episode_metrics`` owns fixed full-batch completed-episode buffers, cleared
    at the start of each step/initialization. Multiple resets in one boundary
    add without overwriting. Cross-step accumulation belongs to consumers.
    """

    def __init__(self, num_envs: int) -> None:
        self._num_envs = num_envs
        self._names: set[str] = set()
        self.terms: dict[str, MetricTerm] = {}
        self.metrics: dict[str, torch.Tensor] = {}
        self._reductions: dict[str, Literal["mean", "sum", "last", "max"]] = {}
        self._values: dict[str, torch.Tensor] = {}
        self._steps: dict[str, torch.Tensor] = {}
        self.episode_metrics: dict[str, EpisodeMetricBatch] = {}

    def reserve(self, names: Iterable[str]) -> None:
        """Reserve final display names before their tensor views are available."""
        names = tuple(names)
        seen = set(self._names)
        for name in names:
            if name in seen:
                raise ValueError(f"Duplicate metric name: {name!r}")
            seen.add(name)
        self._names.update(names)

    def register(self, declared: Mapping[str, torch.Tensor]) -> None:
        """Borrow stable term-owned exports into the shared metric namespace."""
        self.reserve(declared)
        self.metrics.update(declared)

    def build_terms(self, cfgs: Mapping[str, MetricTermCfg], context: BuildContext) -> None:
        """Assemble independent terms after action and command construction."""
        num_envs = self._num_envs
        for name, cfg in cfgs.items():
            if cfg.reduce not in ("mean", "sum", "last", "max"):
                raise ValueError(f"Manager metric {name!r} has unsupported reduction {cfg.reduce!r}.")
            try:
                created = cfg(context)
            except (TypeError, ValueError) as error:
                raise type(error)(f"Manager term metric.{name}: {error}") from error
            if not isinstance(created, MetricTerm):
                raise TypeError(
                    f"Manager metric {name} __call__() must return MetricTerm, got {type(created).__name__}."
                )
            self.terms[name] = MetricTerm(
                created.dispatch,
                *canonicalize_term_args(created.args, context=f"Manager term metric.{name}"),
                kwargs=canonicalize_term_kwargs(created.kwargs, context=f"Manager term metric.{name}"),
            )
            self._reductions[name] = cfg.reduce
            self._values[name] = torch.zeros(num_envs, dtype=torch.float32)
            self._steps[name] = torch.zeros(num_envs, dtype=torch.int64)
            self.episode_metrics[name] = EpisodeMetricBatch(
                total=torch.zeros(num_envs, dtype=torch.float64),
                count=torch.zeros(num_envs, dtype=torch.int64),
            )
            self.reserve((f"episode/{name}",))
            self.register({f"step/{name}": torch.zeros(num_envs, dtype=torch.float32)})

    def accumulate(self, name: str, value: torch.Tensor) -> None:
        """Fold one ``(num_envs,)`` sample into Torch-owned state, compile-safe."""
        values = self._values[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Manager metric {name!r} must return a torch.Tensor.")
        if value.shape != values.shape:
            raise ValueError(f"Manager metric {name!r} must return shape {values.shape}, got {value.shape}.")
        self.metrics[f"step/{name}"].copy_(value)
        steps = self._steps[name]
        reduction = self._reductions[name]
        if reduction in ("mean", "sum"):
            values.add_(value)
        elif reduction == "last":
            values.copy_(value)
        else:
            # The first sample seeds max, including all-negative episodes.
            values.copy_(torch.where(steps == 0, value, torch.maximum(values, value)))
        steps.add_(1)

    def reset(self, env_ids: torch.Tensor) -> None:
        """Stage completed episodes and clear only the selected original rows.

        Output stays vectorized by original environment row: reset does
        not reduce across environments or extract host scalars. Zero-step rows
        contribute neither a value nor a count. Mean reductions normalize each
        episode before staging, so every completed episode has equal weight.
        """
        for name, values in self._values.items():
            steps = self._steps[name]
            selected_steps = steps[env_ids]
            valid = selected_steps > 0
            reduced = values[env_ids]
            if self._reductions[name] == "mean":
                reduced = reduced / selected_steps.clamp_min(1)
            ended = self.episode_metrics[name]
            ended.total[env_ids] += torch.where(valid, reduced, 0.0).to(torch.float64)
            ended.count[env_ids] += valid.to(torch.int64)
            values[env_ids] = 0
            steps[env_ids] = 0

    def begin_step(self) -> None:
        """Invalidate the previous boundary's outputs, keeping ongoing episodes."""
        for ended in self.episode_metrics.values():
            ended.total.zero_()
            ended.count.zero_()
