# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Standalone Torch SKRL models and shared MLP builders."""

from __future__ import annotations

from collections.abc import Sequence

import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model

from motrix_rl_skrl.config import SkrlModelsCfg

ACTIVATION_FN: dict[str, type[nn.Module]] = {
    "elu": nn.ELU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "leaky_relu": nn.LeakyReLU,
    "selu": nn.SELU,
}


def resolve_activations(activation_names: Sequence[str], hiddens: Sequence[int]) -> list[type[nn.Module]]:
    """Resolve activation module classes for each hidden layer."""
    if len(activation_names) == 1:
        return [ACTIVATION_FN[activation_names[0]]] * len(hiddens)
    if len(activation_names) != len(hiddens):
        raise ValueError(
            f"hidden_activation length ({len(activation_names)}) must be 1 or match hiddens length ({len(hiddens)})"
        )
    return [ACTIVATION_FN[name] for name in activation_names]


def build_mlp(
    input_size: int,
    hidden_sizes: Sequence[int],
    activations: Sequence[type[nn.Module]],
) -> nn.Sequential:
    """Build a feed-forward MLP from hidden layer sizes and activation classes."""
    layers: list[nn.Module] = []
    current_size = input_size
    for hidden_size, act in zip(hidden_sizes, activations):
        layers.append(nn.Linear(current_size, hidden_size))
        layers.append(act())
        current_size = hidden_size
    return nn.Sequential(*layers)


class SpatialSoftmax(nn.Module):
    """Map spatial feature maps to expected normalized (x, y) keypoint coordinates."""

    pos_x: torch.Tensor
    pos_y: torch.Tensor

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        ys = torch.linspace(-1.0, 1.0, height)
        xs = torch.linspace(-1.0, 1.0, width)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("pos_x", grid_x.reshape(1, 1, -1))
        self.register_buffer("pos_y", grid_y.reshape(1, 1, -1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = features.shape
        logits = features.reshape(batch, channels, -1)
        logits = F.layer_norm(logits, (logits.shape[-1],)) * 2.0
        weights = torch.softmax(logits, dim=-1)
        expected_x = (weights * self.pos_x).sum(dim=-1)
        expected_y = (weights * self.pos_y).sum(dim=-1)
        return torch.cat((expected_x, expected_y), dim=-1)


class SharedImageModel(GaussianMixin, DeterministicMixin, Model):
    """Shared CNN + SpatialSoftmax encoder with independent policy and value MLP heads.

    During training, ``compute(..., role="policy")`` caches the encoded features for
    one immediate paired ``compute(..., role="value")`` call on the exact same batch
    (matching tensor identity + version, or identical values via ``torch.equal``,
    under the same autograd mode). Any prior cache entry is cleared before encoding
    and consumed on the first ``value`` call, so standalone, interleaved, mutated,
    or mismatched-input ``value`` calls never reuse stale features.
    """

    def __init__(
        self,
        observation_space: gym.Space,
        state_space: gym.Space,
        action_space: gym.Space,
        device: torch.device | str,
        *,
        models_cfg: SkrlModelsCfg,
        **kwargs,
    ) -> None:
        if observation_space != state_space:
            raise ValueError("SharedImageModel requires matching observation_space and state_space")
        if observation_space.shape is None or len(observation_space.shape) != 3:
            raise ValueError("SharedImageModel expects 3D (channels, height, width) observations")

        policy_cfg = models_cfg.policy
        value_cfg = models_cfg.value
        if not policy_cfg.hiddens:
            raise ValueError("SharedImageModel requires at least one policy hidden layer")
        if not value_cfg.hiddens:
            raise ValueError("SharedImageModel requires at least one value hidden layer")

        Model.__init__(
            self,
            observation_space=observation_space,
            state_space=state_space,
            action_space=action_space,
            device=device,
            **kwargs,
        )
        GaussianMixin.__init__(
            self,
            clip_actions=policy_cfg.clip_actions,
            clip_log_std=policy_cfg.clip_log_std,
            min_log_std=policy_cfg.min_log_std,
            max_log_std=policy_cfg.max_log_std,
            reduction=policy_cfg.reduction,
        )
        DeterministicMixin.__init__(self, clip_actions=value_cfg.clip_actions)

        self._in_channels, self._height, self._width = observation_space.shape
        policy_acts = resolve_activations(policy_cfg.hidden_activation, policy_cfg.hiddens)
        value_acts = resolve_activations(value_cfg.hidden_activation, value_cfg.hiddens)

        self.encoder = nn.Sequential(
            nn.Conv2d(self._in_channels, 32, kernel_size=5, stride=2),
            nn.ELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2),
            nn.ELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
        )
        with torch.no_grad():
            sample = self.encoder(torch.zeros(1, self._in_channels, self._height, self._width))
        self.spatial_softmax = SpatialSoftmax(sample.shape[2], sample.shape[3])
        feature_dim = sample.shape[1] * 2

        self.policy_net = build_mlp(feature_dim, policy_cfg.hiddens, policy_acts)
        self.value_net = build_mlp(feature_dim, value_cfg.hiddens, value_acts)
        self.mean_layer = nn.Linear(policy_cfg.hiddens[-1], self.num_actions)
        nn.init.orthogonal_(self.mean_layer.weight, gain=0.01)
        nn.init.zeros_(self.mean_layer.bias)
        self.log_std_parameter = nn.Parameter(torch.full((self.num_actions,), policy_cfg.initial_log_std))
        self.value_layer = nn.Linear(value_cfg.hiddens[-1], 1)
        self._cached_input: torch.Tensor | None = None
        self._cached_input_version: int = -1
        self._cached_grad_enabled: bool = False
        self._cached_features: torch.Tensor | None = None

    def act(self, inputs, role):
        if role == "policy":
            return GaussianMixin.act(self, inputs, role=role)
        if role == "value":
            return DeterministicMixin.act(self, inputs, role=role)
        raise ValueError(f"Unsupported model role: {role!r}")

    def train(self, mode: bool = True):
        if not mode:
            self._clear_feature_cache()
        return super().train(mode)

    def _clear_feature_cache(self) -> None:
        self._cached_input = None
        self._cached_input_version = -1
        self._cached_grad_enabled = False
        self._cached_features = None

    def _store_feature_cache(self, obs: torch.Tensor, features: torch.Tensor) -> None:
        if self.training:
            self._cached_input = obs
            self._cached_input_version = obs._version
            self._cached_grad_enabled = torch.is_grad_enabled()
            self._cached_features = features

    def _consume_cached_features(self, obs: torch.Tensor) -> torch.Tensor | None:
        cached_input = self._cached_input
        cached_version = self._cached_input_version
        cached_grad_enabled = self._cached_grad_enabled
        cached_features = self._cached_features
        self._clear_feature_cache()

        if not self.training or cached_features is None or cached_input is None:
            return None
        if cached_grad_enabled != torch.is_grad_enabled():
            return None
        if obs is cached_input:
            return cached_features if obs._version == cached_version else None
        if (
            obs.shape == cached_input.shape
            and obs.dtype == cached_input.dtype
            and obs.device == cached_input.device
            and torch.equal(obs, cached_input)
        ):
            return cached_features
        return None

    def _encode_images(self, images: torch.Tensor) -> torch.Tensor:
        return self.spatial_softmax(self.encoder(images))

    def _to_images(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.reshape(-1, self._in_channels, self._height, self._width)

    def _encode_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self._encode_images(self._to_images(obs))

    def compute(self, inputs, role):
        if role == "policy":
            self._clear_feature_cache()
            obs = inputs["observations"]
            features = self._encode_obs(obs)
            self._store_feature_cache(obs, features)
            mean = self.mean_layer(self.policy_net(features))
            return mean, {"log_std": self.log_std_parameter}
        if role == "value":
            obs = inputs.get("states")
            if obs is None:
                obs = inputs["observations"]
            features = self._consume_cached_features(obs)
            if features is None:
                features = self._encode_obs(obs)
            value = self.value_layer(self.value_net(features))
            return value, {}
        raise ValueError(f"Unsupported model role: {role!r}")


class HorizontalFlipOddActionImageModel(SharedImageModel):
    """Shared visual model enforcing horizontal-flip odd-action / even-value symmetry.

    Reuses ``SharedImageModel``'s CNN + SpatialSoftmax encoder and MLP heads while
    enforcing horizontal reflection equivariance for 1D actions: flipping the input
    image horizontally negates the predicted action mean (odd policy) and preserves
    the state value (even value).
    """

    def __init__(
        self,
        observation_space: gym.Space,
        state_space: gym.Space,
        action_space: gym.Space,
        device: torch.device | str,
        *,
        models_cfg: SkrlModelsCfg,
        **kwargs,
    ) -> None:
        super().__init__(
            observation_space=observation_space,
            state_space=state_space,
            action_space=action_space,
            device=device,
            models_cfg=models_cfg,
            **kwargs,
        )
        if self.num_actions != 1:
            raise ValueError(
                f"HorizontalFlipOddActionImageModel requires a 1D action space, got num_actions={self.num_actions}"
            )

    def _encode_obs(self, obs: torch.Tensor) -> torch.Tensor:
        images = self._to_images(obs)
        paired = torch.cat((images, torch.flip(images, dims=(-1,))), dim=0)
        return self._encode_images(paired)

    def compute(self, inputs, role):
        if role == "policy":
            self._clear_feature_cache()
            obs = inputs["observations"]
            features = self._encode_obs(obs)
            self._store_feature_cache(obs, features)
            mean = self.mean_layer(self.policy_net(features))
            mean_orig, mean_flip = mean.chunk(2, dim=0)
            return 0.5 * (mean_orig - mean_flip), {"log_std": self.log_std_parameter}
        if role == "value":
            obs = inputs.get("states")
            if obs is None:
                obs = inputs["observations"]
            features = self._consume_cached_features(obs)
            if features is None:
                features = self._encode_obs(obs)
            value = self.value_layer(self.value_net(features))
            val_orig, val_flip = value.chunk(2, dim=0)
            return 0.5 * (val_orig + val_flip), {}
        raise ValueError(f"Unsupported model role: {role!r}")


def _build_shared_model_mapping(
    model_cls: type[SharedImageModel],
    *,
    observation_space: gym.Space,
    state_space: gym.Space,
    action_space: gym.Space,
    device: torch.device | str,
    models_cfg: SkrlModelsCfg,
) -> dict[str, Model]:
    if models_cfg.separate or observation_space != state_space:
        raise ValueError(f"{model_cls.__name__} requires models.separate=False and matching observation/state spaces")
    model = model_cls(
        observation_space=observation_space,
        state_space=state_space,
        action_space=action_space,
        device=device,
        models_cfg=models_cfg,
    ).to(device)
    return {"policy": model, "value": model}


def make_shared_image_models(
    *,
    observation_space: gym.Space,
    state_space: gym.Space,
    action_space: gym.Space,
    device: torch.device | str,
    models_cfg: SkrlModelsCfg,
) -> dict[str, Model]:
    """Instantiate a shared generic CNN + SpatialSoftmax policy/value model."""
    return _build_shared_model_mapping(
        SharedImageModel,
        observation_space=observation_space,
        state_space=state_space,
        action_space=action_space,
        device=device,
        models_cfg=models_cfg,
    )


def make_horizontal_flip_odd_action_image_models(
    *,
    observation_space: gym.Space,
    state_space: gym.Space,
    action_space: gym.Space,
    device: torch.device | str,
    models_cfg: SkrlModelsCfg,
) -> dict[str, Model]:
    """Instantiate a shared visual model with horizontal-flip odd-action / even-value symmetry."""
    return _build_shared_model_mapping(
        HorizontalFlipOddActionImageModel,
        observation_space=observation_space,
        state_space=state_space,
        action_space=action_space,
        device=device,
        models_cfg=models_cfg,
    )
