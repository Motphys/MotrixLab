# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""SKRL tracking tags over shared Torch environment diagnostics."""

from collections.abc import Mapping

import torch

from motrix_env_core.rl.metrics import EpisodeMetricBatch
from motrix_rl.log.metric_buffer import MetricBuffer
from motrix_rl.log.reward_diagnostics import RewardDiagnostics


class SkrlDiagnostics:
    """Keep environment diagnostics without duplicating SKRL return/length stats."""

    def __init__(self) -> None:
        self._rewards = RewardDiagnostics()
        self._episodes = MetricBuffer()

    def record_episodes(self, episodes: Mapping[str, EpisodeMetricBatch]) -> None:
        self._episodes.record(episodes)

    def record_step(
        self,
        *,
        reward_terms: Mapping[str, torch.Tensor],
        gauges: Mapping[str, float],
        done: torch.Tensor,
    ) -> dict[str, float]:
        samples = self._rewards.record_step(reward_terms, done)
        values = {}
        pending: dict[torch.device, dict[str, torch.Tensor]] = {}
        for prefix, terms in (("Reward Instant / ", samples.instant), ("Reward Total/ ", samples.completed)):
            for name, sample in terms.items():
                for label, scalar in (("mean", sample.mean), ("min", sample.min), ("max", sample.max)):
                    key = f"{prefix}{name} ({label})"
                    if scalar.is_cuda:
                        pending.setdefault(scalar.device, {})[key] = scalar
                    else:
                        values[key] = scalar.item()
        # Keep the shared reward reductions on device until all terms are ready.
        for batch in pending.values():
            values.update(zip(batch, torch.stack(list(batch.values())).tolist(), strict=True))
        for name, value in gauges.items():
            for reduction in ("mean", "min", "max"):
                values[f"metrics / {name} ({reduction})"] = value
        return values

    def collect_episodes(self) -> dict[str, float]:
        return {
            f"metrics / episode/{name} (mean)": summary.total / summary.count
            for name, summary in self._episodes.collect({}).episodes.items()
        }
