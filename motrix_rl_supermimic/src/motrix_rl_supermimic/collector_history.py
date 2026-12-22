# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector-owned online policy windows on the inference device."""

from collections.abc import Mapping

import torch

from motrix_rl_supermimic.perception import PerceptionEncoder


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


class PerceptionHistoryCache:
    """Cache per-frame encoder latents across sliding windows in ``history_mode='all'``.

    Retains raw sensor windows so newly installed encoder snapshots rebuild the
    entire latent window without mixing encodings across weight versions. Custom
    encoders that override ``encode_history`` bypass incremental caching.
    """

    def __init__(
        self,
        encoder: PerceptionEncoder,
        initial_raw: Mapping[str, torch.Tensor],
        length: int,
    ) -> None:
        self.encoder = encoder
        self.length = length
        self._raw_histories = (
            {k: CollectorHistory.from_frame(x, length) for k, x in initial_raw.items()}
            if encoder.history_mode == "all"
            else {}
        )
        self._cache_latents = encoder.history_mode == "all" and encoder.framewise_history
        with torch.no_grad():
            self._latent_history = (
                CollectorHistory.from_frame(encoder(initial_raw), length) if self._cache_latents else None
            )

    @torch.no_grad()
    def window(self, current_raw: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if self._latent_history is not None:
            return self._latent_history.window
        if self._raw_histories:
            return self.encoder.encode_history({k: buf.window for k, buf in self._raw_histories.items()})
        return self.encoder.encode_history({k: x[:, None] for k, x in current_raw.items()})

    @torch.no_grad()
    def append(self, raw_frame: Mapping[str, torch.Tensor], episode_reset: torch.Tensor) -> None:
        for k, buf in self._raw_histories.items():
            buf.append(raw_frame[k], episode_reset)
        if self._latent_history is not None:
            self._latent_history.append(self.encoder(raw_frame), episode_reset)

    @torch.no_grad()
    def invalidate(self) -> None:
        if self._latent_history is not None:
            codes = self.encoder({k: buf.window for k, buf in self._raw_histories.items()})
            self._latent_history.window.copy_(codes)
