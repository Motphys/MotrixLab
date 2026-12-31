# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector-local smoothness metrics for the behavior policy before exploration noise."""

import torch

from motrix_env_core.rl.metrics import CollectedMetrics, MetricSummary


class MeanActionMetrics:
    """Per-episode first and second differences of the actual sampling distribution mean."""

    def __init__(self, lanes: int, width: int, device: torch.device) -> None:
        self.previous = torch.zeros(lanes, width, device=device)
        self.delta = torch.zeros_like(self.previous)
        self.steps = torch.zeros(lanes, device=device)
        self.sums = torch.zeros(2, lanes, device=device)
        self.completed = torch.zeros(3, device=device, dtype=torch.float32)

    @torch.no_grad()
    def record(self, mean: torch.Tensor, done: torch.Tensor) -> None:
        delta = mean - self.previous
        jerk = delta - self.delta
        self.sums[0].add_(delta.square().mean(-1).sqrt())
        self.sums[1].add_(jerk.square().mean(-1).sqrt())
        self.steps.add_(1)
        # Each completed episode contributes one mean, independent of length.
        self.completed[:2].add_(torch.where(done, self.sums / self.steps, 0.0).sum(-1))
        self.completed[2].add_(done.float().sum())
        self.steps.masked_fill_(done, 0)
        self.sums.masked_fill_(done, 0)
        self.previous.copy_(mean).masked_fill_(done[:, None], 0)
        self.delta.copy_(delta).masked_fill_(done[:, None], 0)

    def drain(self) -> CollectedMetrics:
        """Transfer only three scalars per chunk; unfinished lanes keep their history."""
        delta, jerk, count = self.completed.tolist()
        self.completed.zero_()
        if not count:
            return CollectedMetrics()
        return CollectedMetrics(
            episodes={
                "mean_action_delta_rms": MetricSummary(delta, int(count)),
                "mean_action_jerk_rms": MetricSummary(jerk, int(count)),
            }
        )
