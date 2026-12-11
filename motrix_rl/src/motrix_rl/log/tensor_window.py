# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Device-resident scalar diagnostics with host conversion only at logging boundaries."""

from collections.abc import Mapping
from typing import Literal

import torch

TensorReduction = Literal["mean", "range"]


def scalar_metrics_to_host(metrics: Mapping[str, float | torch.Tensor]) -> dict[str, float]:
    """Materialize scalar metrics with one host transfer per accelerator at report time."""
    result: dict[str, float] = {}
    device_metrics: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
    for name, value in metrics.items():
        if isinstance(value, torch.Tensor) and value.device.type != "cpu":
            device_metrics.setdefault(value.device, []).append((name, value.detach().reshape(())))
        else:
            result[name] = float(value)
    for samples in device_metrics.values():
        names, values = zip(*samples, strict=True)
        result.update(zip(names, torch.stack(values).tolist(), strict=True))
    return result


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


class DeviceEpisodeHistory:
    """Keep the recent completions on the simulation device, newest first."""

    def __init__(self, num_envs: int, device: torch.device, capacity: int = 100) -> None:
        self.capacity = capacity
        self.ids = torch.arange(num_envs, device=device)
        self.positions = torch.arange(capacity, device=device)
        self.count = torch.zeros((), device=device, dtype=torch.int64)
        self.history = torch.zeros((2, capacity), dtype=torch.float64, device=device)
        self.width = min(num_envs, capacity)

    def append(self, returns: torch.Tensor, lengths: torch.Tensor, done: torch.Tensor) -> None:
        # Larger environment IDs finish later in the host loop for a tied step.
        ids = torch.where(done, self.ids, -1).topk(self.width).values.clamp_min_(0)
        completed = done.sum()
        new_ids = ids[self.positions.clamp_max(self.width - 1)]
        old_positions = (self.positions - completed).clamp_min_(0)
        newest = torch.stack((returns[new_ids].double(), lengths[new_ids]))
        self.history = torch.where(self.positions < completed, newest, self.history[:, old_positions])
        self.count.add_(completed)

    def add(self, newest: torch.Tensor) -> None:
        self.history = torch.cat((newest, self.history), dim=1)[:, : self.capacity]
        self.count.add_(newest.shape[1])

    def summary(self) -> tuple[float, float, int]:
        # Empty history naturally reports NaN. Only these three scalars cross devices.
        means = self.history.sum(dim=1) / self.count.clamp_max(self.capacity)
        ret, length, count = torch.cat((means, self.count.reshape(1))).tolist()
        return ret, length, int(count)
