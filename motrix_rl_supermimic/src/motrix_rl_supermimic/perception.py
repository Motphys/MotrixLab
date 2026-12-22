# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Task-owned sensor fields, deployable encoders and representation learning."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch
from torch import nn

from motrix_env_core.config import configclass
from motrix_env_core.sim.read import SimDataQuery
from motrix_rl.transport.schema import TransitionField

Raw = Mapping[str, torch.Tensor]
_CHUNK = 1024


class PerceptionEncoder(nn.Module, ABC):
    """Deployable mapping from named sensor tensors to one code per frame."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.latent_dim = latent_dim

    @abstractmethod
    def forward(self, raw: Raw) -> torch.Tensor:
        """Preserve leading batch dimensions of the named input fields."""
        raise NotImplementedError


class PerceptionModel(nn.Module):
    """Learner-owned representation. Only the encoder is published for inference."""

    # Set when the auxiliary loss also needs current frames beyond the window start.
    needs_window_inputs: bool = False

    def __init__(self, encoder: PerceptionEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.latent_dim = encoder.latent_dim

    @torch.no_grad()
    def encode_targets(self, next_raw: Raw) -> torch.Tensor:
        batch, window = next(iter(next_raw.values())).shape[:2]
        frames = {k: x.flatten(0, 1) for k, x in next_raw.items()}
        codes = [
            self.encoder({k: x[i : i + _CHUNK] for k, x in frames.items()}) for i in range(0, batch * window, _CHUNK)
        ]
        return torch.cat(codes).reshape(batch, window, self.latent_dim)

    def backward_representation(self, batch: Raw, *, autocast_dtype: torch.dtype | None) -> torch.Tensor | None:
        """Accumulate task-specific auxiliary gradients, returning a detached loss.

        Return None to learn the encoder through the dynamics loss instead.
        """
        return None


@configclass
class PerceptionCfg(ABC):
    """Each replay field names a single-frame Manager observation group."""

    queries: tuple[SimDataQuery, ...] = ()

    @property
    @abstractmethod
    def storage_fields(self) -> tuple[TransitionField, ...]:
        raise NotImplementedError

    @property
    @abstractmethod
    def inference_fields(self) -> tuple[str, ...]:
        raise NotImplementedError

    @property
    def inference_layout(self) -> tuple[TransitionField, ...]:
        fields = {f.name: f for f in self.storage_fields}
        return tuple(fields[k] for k in self.inference_fields)

    @abstractmethod
    def capture_rows(self, sim_views: Mapping[SimDataQuery, torch.Tensor], env_ids: torch.Tensor) -> Raw:
        """Transform pre-reset reads into compact rows of all declared fields."""
        raise NotImplementedError

    @abstractmethod
    def build_model(self, latent_dim: int) -> PerceptionModel:
        raise NotImplementedError


def sensor_frames(obs: Raw, fields: tuple[TransitionField, ...]) -> dict[str, torch.Tensor]:
    """Restore (batch, *field_shape) from single-frame Manager observations."""
    return {f.name: obs[f.name].reshape(len(obs[f.name]), *f.per_env_shape) for f in fields}
