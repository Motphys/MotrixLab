# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Task-owned sensor fields, deployable encoders and representation learning."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Literal

import torch
from torch import nn

from motrix_env_core.config import configclass
from motrix_env_core.sim.read import SimDataQuery
from motrix_rl.transport.schema import TransitionField
from motrix_rl_supermimic.networks import Activation, build_activation

Raw = Mapping[str, torch.Tensor]
HistoryMode = Literal["all", "latest"]
_CHUNK = 1024


class PerceptionEncoder(nn.Module, ABC):
    """Deployable mapping from named sensor tensors to one code per frame."""

    def __init__(self, latent_dim: int, history_mode: HistoryMode = "all") -> None:
        super().__init__()
        if history_mode not in ("all", "latest"):
            raise ValueError(f"Unknown perception history mode {history_mode!r}")
        self.latent_dim = latent_dim
        self.history_mode = history_mode

    @abstractmethod
    def forward(self, raw: Raw) -> torch.Tensor:
        """Preserve leading batch dimensions of the named input fields."""
        raise NotImplementedError

    def encode_history(self, raw: Raw) -> torch.Tensor:
        """Encode oldest-first frames with the current inference weights.

        Returns ``(batch, 1, latent_dim)`` when ``history_mode == "latest"`` and
        ``(batch, time, latent_dim)`` when ``history_mode == "all"``.
        """
        if self.history_mode == "latest":
            return self({k: x[:, -1:] for k, x in raw.items()})
        return self(raw)

    @property
    def framewise_history(self) -> bool:
        """Whether ``encode_history`` is the default per-frame implementation."""
        return type(self).encode_history is PerceptionEncoder.encode_history


class PerceptionModel(nn.Module):
    """Learner-owned representation. Only the encoder is published for inference."""

    def __init__(self, encoder: PerceptionEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.latent_dim = encoder.latent_dim

    def encode_step(self, raw: Raw) -> torch.Tensor:
        return self.encoder(raw)

    @torch.no_grad()
    def encode_targets(self, next_raw: Raw) -> torch.Tensor:
        batch, window = next(iter(next_raw.values())).shape[:2]
        frames = {k: x.flatten(0, 1) for k, x in next_raw.items()}
        codes = [
            self.encode_step({k: x[i : i + _CHUNK] for k, x in frames.items()})
            for i in range(0, batch * window, _CHUNK)
        ]
        return torch.cat(codes).reshape(batch, window, self.latent_dim)

    def backward_representation(
        self, batch: Raw, *, budget: int, autocast_dtype: torch.dtype | None
    ) -> torch.Tensor | None:
        """Accumulate auxiliary gradients and return detached loss, if applicable."""
        return None

    def needs_window_inputs(self, *, budget: int) -> bool:
        """Whether representation training reads sensor frames beyond the window start."""
        return False


@configclass
class PerceptionCfg(ABC):
    """Each replay field names a Manager observation group with the same frame layout."""

    queries: tuple[SimDataQuery, ...] = ()
    history_mode: HistoryMode = "all"

    def history_length(self, policy_history: int) -> int:
        if self.history_mode not in ("all", "latest"):
            raise ValueError(f"Unknown perception history mode {self.history_mode!r}")
        return 1 if self.history_mode == "latest" else policy_history

    @property
    @abstractmethod
    def storage_fields(self) -> tuple[TransitionField, ...]:
        raise NotImplementedError

    @property
    @abstractmethod
    def inference_fields(self) -> tuple[str, ...]:
        raise NotImplementedError

    @property
    def target_fields(self) -> tuple[str, ...]:
        """Override for a target encoder that consumes privileged sensor fields."""
        return self.inference_fields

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


def sensor_history(obs: Raw, fields: tuple[TransitionField, ...]) -> dict[str, torch.Tensor]:
    """Restore (batch, time, *field_shape) from published Manager observations."""
    return {f.name: obs[f.name].reshape(len(obs[f.name]), -1, *f.per_env_shape) for f in fields}


class ImageEncoder2D(PerceptionEncoder):
    def __init__(
        self,
        shape: tuple[int, int],
        latent_dim: int,
        *,
        in_channels: int,
        input_key: str,
        activation: Activation = "elu",
        history_mode: HistoryMode = "all",
        input_scale: float = 1.0,
    ) -> None:
        super().__init__(latent_dim, history_mode)
        self.input_key = input_key
        self.input_scale = input_scale
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            build_activation(activation),
            nn.Conv2d(32, 32, 3, padding=1),
            build_activation(activation),
            nn.Flatten(),
            nn.Linear(32 * math.prod(shape), latent_dim),
            build_activation(activation),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, raw: Raw) -> torch.Tensor:
        image = raw[self.input_key]
        frames = image.reshape(-1, *image.shape[-3:]).to(self.net[0].weight.dtype)
        return self.net(frames * self.input_scale).reshape(*image.shape[:-3], self.latent_dim)


class ImageDecoder2D(nn.Module):
    def __init__(
        self,
        shape: tuple[int, int],
        latent_dim: int,
        *,
        out_channels: int,
        activation: Activation = "elu",
        bounded_output: bool = False,
    ) -> None:
        super().__init__()
        self.grid = tuple((n + 3) // 4 for n in shape)
        self.fc = nn.Sequential(nn.Linear(latent_dim, 32 * math.prod(self.grid)), build_activation(activation))
        self.net = nn.Sequential(
            nn.ConvTranspose2d(32, 32, 3, stride=2, padding=1, output_padding=tuple(((n - 1) // 2) % 2 for n in shape)),
            build_activation(activation),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=tuple((n - 1) % 2 for n in shape)),
            build_activation(activation),
            nn.Conv2d(16, out_channels, 3, padding=1),
            nn.Sigmoid() if bounded_output else nn.Identity(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        image = self.net(self.fc(latent).reshape(-1, 32, *self.grid))
        return image.reshape(*latent.shape[:-1], *image.shape[-3:])


class ImageAutoencoder(PerceptionModel):
    def __init__(self, encoder: ImageEncoder2D, decoder: ImageDecoder2D, target_key: str, target_scale: float) -> None:
        super().__init__(encoder)
        self.decoder = decoder
        self.input_key = encoder.input_key
        self.target_key = target_key
        self.target_scale = target_scale

    def backward_representation(self, batch: Raw, *, budget: int, autocast_dtype: torch.dtype | None) -> torch.Tensor:
        weights = batch["mask"].flatten()
        count = (weights[:budget] if budget else weights).sum().clamp_min(1)
        if not budget:
            count = count * 2
        loss = count.new_zeros(())
        for prefix in ("next_",) if budget else ("", "next_"):
            images = batch[prefix + self.input_key].flatten(0, 1)
            targets = batch[prefix + self.target_key].flatten(0, 1)
            limit = min(budget, len(images)) if budget else len(images)
            for i in range(0, limit, _CHUNK):
                chunk = slice(i, min(i + _CHUNK, limit))
                with torch.autocast(
                    "cuda", dtype=autocast_dtype, enabled=images.is_cuda and autocast_dtype is not None
                ):
                    code = self.encode_step({self.input_key: images[chunk]})
                    decoded = self.decoder(code)
                error = (decoded.float() - targets[chunk].float() * self.target_scale).abs().flatten(1).mean(1)
                part = (error * weights[chunk]).sum() / count
                part.backward()
                loss += part.detach()
        return loss

    def needs_window_inputs(self, *, budget: int) -> bool:
        return budget == 0


@configclass(kw_only=True)
class ImagePerceptionCfg(PerceptionCfg):
    """CHW image codec. Override capture_rows for task-specific transforms such as denoising."""

    shape: tuple[int, int]
    input_key: str
    in_channels: int = 1
    dtype: torch.dtype = torch.float16
    target_key: str | None = None
    out_channels: int | None = None
    target_dtype: torch.dtype | None = None
    activation: Activation = "elu"
    bounded_output: bool = False

    @property
    def storage_fields(self) -> tuple[TransitionField, ...]:
        if self.target_key is None and (
            self.out_channels not in (None, self.in_channels) or self.target_dtype not in (None, self.dtype)
        ):
            raise ValueError("A separate target channel count or dtype requires target_key")
        fields = (TransitionField(self.input_key, (self.in_channels, *self.shape), self.dtype),)
        if self.target_key is not None:
            fields += (
                TransitionField(
                    self.target_key,
                    (self.out_channels or self.in_channels, *self.shape),
                    self.target_dtype or self.dtype,
                ),
            )
        return fields

    @property
    def inference_fields(self) -> tuple[str, ...]:
        return (self.input_key,)

    def capture_rows(self, sim_views: Mapping[SimDataQuery, torch.Tensor], env_ids: torch.Tensor) -> Raw:
        # MotrixSim camera reads use (N,H,W) for scalars and (N,H,W,C) for vectors.
        frames = {}
        for f, query in zip(self.storage_fields, self.queries, strict=True):
            image = sim_views[query][env_ids]
            frames[f.name] = image.unsqueeze(1) if image.ndim == 3 else image.movedim(-1, 1)
        return frames

    def build_model(self, latent_dim: int) -> ImageAutoencoder:
        target = self.storage_fields[-1]
        encoder = ImageEncoder2D(
            self.shape,
            latent_dim,
            in_channels=self.in_channels,
            input_key=self.input_key,
            activation=self.activation,
            history_mode=self.history_mode,
            input_scale=1 / 255 if self.dtype == torch.uint8 else 1,
        )
        decoder = ImageDecoder2D(
            self.shape,
            latent_dim,
            out_channels=target.per_env_shape[0],
            activation=self.activation,
            bounded_output=self.bounded_output,
        )
        return ImageAutoencoder(encoder, decoder, target.name, 1 / 255 if target.dtype == torch.uint8 else 1)
