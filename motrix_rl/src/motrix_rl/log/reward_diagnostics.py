# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Per-transition reward diagnostics, independent of a logger or RL library."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ReductionStats:
    mean: torch.Tensor
    min: torch.Tensor
    max: torch.Tensor


@dataclass(frozen=True)
class RewardTermSamples:
    instant: Mapping[str, ReductionStats]
    completed: Mapping[str, ReductionStats]


def _reduce(value: torch.Tensor) -> ReductionStats:
    return ReductionStats(value.mean(), value.min(), value.max())


class RewardDiagnostics:
    """Own per-lane term totals; reporting never resets unfinished episodes.

    Completed samples summarize only the lanes ending in this transition. The
    consumer chooses how to aggregate these batches across its output window.
    Inputs are borrowed, while cumulative totals and returned reductions are owned.
    """

    def __init__(self) -> None:
        self._totals: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def record_step(self, reward_terms: Mapping[str, torch.Tensor], done: torch.Tensor) -> RewardTermSamples:
        instant = {}
        for name, value in reward_terms.items():
            value = value.detach()
            instant[name] = _reduce(value)
            if name not in self._totals:
                self._totals[name] = torch.zeros_like(value)
            self._totals[name].add_(value)
        completed = {}
        done = done.reshape(-1)
        if done.any():
            for name, total in self._totals.items():
                selected = done.to(total.device)
                completed[name] = _reduce(total[selected])
                total[selected] = 0
        return RewardTermSamples(instant, completed)
