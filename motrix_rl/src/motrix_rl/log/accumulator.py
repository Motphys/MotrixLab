# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Host metric accumulation shared by independently drained output windows."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

from motrix_env_core.rl.metrics import MetricSummary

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
        self._summaries: dict[str, MetricSummary] = {}

    def record(self, metrics: Mapping[str, float | Iterable[float] | MetricSummary]) -> None:
        """Record gauges or additive summaries; names never imply aggregation.

        Mean weights individual samples, not per-call means. Empty iterables
        remain missing observations; nonfinite samples are retained. Summaries
        retain total/count independently of the ordinary gauge reduction policy.
        A key must keep one input kind until the window is cleared or discarded.
        """
        for key, value in metrics.items():
            if isinstance(value, MetricSummary):
                if key in self._metrics:
                    raise ValueError(f"Metric {key!r} mixes gauge samples and summaries")
                if value.count:
                    previous = self._summaries.get(key, MetricSummary(0.0, 0))
                    self._summaries[key] = MetricSummary(previous.total + value.total, previous.count + value.count)
                continue
            if key in self._summaries:
                raise ValueError(f"Metric {key!r} mixes gauge samples and summaries")
            samples = (value,) if isinstance(value, (int, float)) else value
            reduction = self._reductions.get(key, self._default_reduction)
            metric = self._metrics.get(key)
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
        """Project this output window to scalars without consuming it."""
        values = {key: metric.value / metric.count for key, metric in self._metrics.items()}
        values.update((name, metric.total / metric.count) for name, metric in self._summaries.items() if metric.count)
        return values

    def discard(self, keys: Iterable[str]) -> None:
        """Drop selected scalar output keys without draining other observations."""
        for key in keys:
            self._metrics.pop(key, None)
            self._summaries.pop(key, None)

    def clear(self) -> None:
        self._metrics.clear()
        self._summaries.clear()

    def __bool__(self) -> bool:
        return bool(self._metrics or self._summaries)
