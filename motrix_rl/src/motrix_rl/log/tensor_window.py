# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Device-resident scalar diagnostics with host conversion only at logging boundaries."""

from collections.abc import Mapping
from typing import Literal

import torch

TensorReduction = Literal["mean", "range"]


class TensorMetricWindow:
    """Accumulate detached scalars using a fixed per-key reduction policy.

    Every key produces a mean; ``range`` additionally produces ``_min`` and
    ``_max``. Each key counts its own samples (e.g. infrequent actor updates).
    Recording never converts tensors to host scalars. Draining owns that sync.
    """

    def __init__(
        self, reductions: Mapping[str, TensorReduction], *, default_reduction: TensorReduction | None = None
    ) -> None:
        self._default_reduction = default_reduction
        self._reductions = dict(reductions)
        for reduction in self._reductions.values():
            if reduction not in ("mean", "range"):
                raise ValueError(f"Unsupported tensor metric reduction: {reduction!r}")
        if default_reduction is not None and default_reduction not in ("mean", "range"):
            raise ValueError(f"Unsupported tensor metric reduction: {default_reduction!r}")
        self._sums: dict[str, torch.Tensor] = {}
        self._counts: dict[str, int] = {}
        self._minimums: dict[str, torch.Tensor] = {}
        self._maximums: dict[str, torch.Tensor] = {}

    def record(self, key: str, value: torch.Tensor) -> None:
        reduction = self._reductions[key] if key in self._reductions else self._default_reduction
        if reduction is None:
            raise KeyError(key)
        sample = value.detach().float()
        if key not in self._sums:
            self._sums[key] = sample.clone()
            self._counts[key] = 1
            if reduction == "range":
                self._minimums[key] = sample.clone()
                self._maximums[key] = sample.clone()
        else:
            self._sums[key] = self._sums[key] + sample
            self._counts[key] += 1
            if reduction == "range":
                self._minimums[key] = torch.minimum(self._minimums[key], sample)
                self._maximums[key] = torch.maximum(self._maximums[key], sample)

    def stats_and_reset(self) -> dict[str, float]:
        """Return window means/extremes as host scalars, then clear all samples."""
        result = {key: (total / self._counts[key]).item() for key, total in self._sums.items()}
        result.update({f"{key}_min": value.item() for key, value in self._minimums.items()})
        result.update({f"{key}_max": value.item() for key, value in self._maximums.items()})
        self._sums.clear()
        self._counts.clear()
        self._minimums.clear()
        self._maximums.clear()
        return result
