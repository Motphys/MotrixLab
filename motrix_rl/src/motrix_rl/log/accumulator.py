# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Host metric accumulation shared by independently drained output windows."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

Reduction = Literal["mean", "last"]


@dataclass
class _Metric:
    value: float = 0.0
    count: int = 0


class MetricAccumulator:
    def __init__(
        self, reductions: Mapping[str, Reduction] | None = None, default_reduction: Reduction = "last"
    ) -> None:
        self._reductions = dict(reductions or {})
        self._default_reduction = default_reduction
        for reduction in (default_reduction, *self._reductions.values()):
            if reduction not in ("mean", "last"):
                raise ValueError(f"Unsupported metric reduction: {reduction!r}")
        self._metrics: dict[str, _Metric] = {}

    def record(self, metrics: Mapping[str, float | Iterable[float]]) -> None:
        for key, value in metrics.items():
            reduction = self._reductions.get(key, self._default_reduction)
            metric = self._metrics.get(key)
            samples = (value,) if isinstance(value, (int, float)) else value
            for sample in samples:
                if metric is None:
                    metric = _Metric()
                    self._metrics[key] = metric
                if reduction == "mean":
                    metric.value += sample
                    metric.count += 1
                else:
                    metric.value = sample
                    metric.count = 1

    def snapshot(self) -> dict[str, float]:
        return {key: metric.value / metric.count for key, metric in self._metrics.items()}

    def discard(self, keys: Iterable[str]) -> None:
        """Drop selected pending metrics without draining other observations."""
        for key in keys:
            self._metrics.pop(key, None)

    def clear(self) -> None:
        self._metrics.clear()

    def __bool__(self) -> bool:
        return bool(self._metrics)
