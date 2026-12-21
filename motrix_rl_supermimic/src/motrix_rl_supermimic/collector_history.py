# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector-owned online policy windows on the inference device."""

import torch


class CollectorHistory:
    """Own oldest-first noisy frames; returned storage is borrowed until update."""

    def __init__(self, window: torch.Tensor) -> None:
        self.window = window
        self._scratch = torch.empty_like(window)

    @classmethod
    def from_frame(cls, frame: torch.Tensor, length: int) -> "CollectorHistory":
        history = cls(frame.new_empty((len(frame), length, *frame.shape[1:])))
        history.initialize(frame)
        return history

    def initialize(self, frame: torch.Tensor) -> None:
        """Repeat the same actual first measurement, without resampling noise."""
        self.window.copy_(frame[:, None].expand_as(self.window))

    def append(self, frame: torch.Tensor, episode_reset: torch.Tensor) -> None:
        """Append the published endpoint; only episode boundaries repeat-fill."""
        self._scratch[:, :-1].copy_(self.window[:, 1:])
        self._scratch[:, -1].copy_(frame)
        torch.where(
            episode_reset.view(-1, *((1,) * (self.window.ndim - 1))), frame[:, None], self._scratch, out=self.window
        )
