# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Gaussian policy, scalar value network and explicit pooled observation stats."""

import math

import torch
from torch import nn

from motrix_rl_appo.config import NetworkCfg


class EmpiricalNormalization(nn.Module):
    """Population moments; forward never changes the inference snapshot."""

    def __init__(self, dim: int, epsilon: float = 1e-2) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.register_buffer("_mean", torch.zeros(1, dim))
        self.register_buffer("_var", torch.ones(1, dim))
        self.register_buffer("_std", torch.ones(1, dim))
        self.register_buffer("count", torch.tensor(0, dtype=torch.int64))

    @torch.no_grad()
    def update(self, obs: torch.Tensor) -> None:
        samples = obs.reshape(-1, self._mean.shape[-1])
        batch_var, batch_mean = torch.var_mean(samples, dim=0, correction=0, keepdim=True)
        batch_count = samples.shape[0]
        total = self.count + batch_count
        delta = batch_mean - self._mean
        # Parallel population-variance merge includes between-group variance.
        variance = (
            self._var * self.count + batch_var * batch_count + delta.square() * self.count * batch_count / total
        ) / total
        self._mean.add_(delta * (batch_count / total))
        self._var.copy_(variance)
        self._std.copy_(variance.sqrt())
        self.count.copy_(total)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self._mean) / (self._std + self.epsilon)


def _mlp(cfg: NetworkCfg, input_dim: int, output_dim: int) -> nn.Sequential:
    activations = {"elu": nn.ELU, "relu": nn.ReLU, "tanh": nn.Tanh}
    layers: list[nn.Module] = []
    previous = input_dim
    for width in cfg.hidden_dims:
        layers.extend((nn.Linear(previous, width), activations[cfg.activation]()))
        previous = width
    layers.append(nn.Linear(previous, output_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, cfg: NetworkCfg, obs_dim: int, action_dim: int) -> None:
        super().__init__()
        self.obs_normalizer = EmpiricalNormalization(obs_dim) if cfg.normalize_observations else nn.Identity()
        self.action_dim = action_dim
        self.state_dependent_std = cfg.state_dependent_std
        self.std_type = cfg.std_type
        self.project_log_std = cfg.std_range is not None
        low, high = cfg.std_range or (math.exp(-20.0), math.exp(2.0))
        self.scale_min, self.scale_max = (math.log(low), math.log(high)) if cfg.std_type == "log" else (low, high)
        initial = math.log(cfg.init_noise_std) if cfg.std_type == "log" else float(cfg.init_noise_std)
        self.mlp = _mlp(cfg, obs_dim, 2 * action_dim if self.state_dependent_std else action_dim)
        if self.state_dependent_std:
            # Start with identical exploration for all observations, then learn the scale head.
            nn.init.zeros_(self.mlp[-1].weight[action_dim:])
            nn.init.constant_(self.mlp[-1].bias[action_dim:], initial)
        elif self.std_type == "log":
            self.log_std = nn.Parameter(torch.full((action_dim,), initial))
        else:
            self.std = nn.Parameter(torch.full((action_dim,), initial))

    def distribution_params(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mean and broadcastable standard deviation in a single forward pass."""
        output = self.mlp(self.obs_normalizer(obs))
        if self.state_dependent_std:
            mean, scale = output.chunk(2, dim=-1)
        else:
            mean = output
            scale = self.log_std if self.std_type == "log" else self.std
        scale = scale.clamp(self.scale_min, self.scale_max)
        return mean, scale.exp() if self.std_type == "log" else scale

    @torch.no_grad()
    def project_std(self) -> None:
        # Keep standalone parameters inside clamp's gradient support after Adam steps.
        if not self.state_dependent_std:
            if self.std_type == "scalar":
                self.std.clamp_(self.scale_min, self.scale_max)
            elif self.project_log_std:
                self.log_std.clamp_(self.scale_min, self.scale_max)

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        output = self.mlp(self.obs_normalizer(obs))
        return output[..., : self.action_dim] if self.state_dependent_std else output

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.distribution_params(obs)
        # Explicit tensor sampling can fuse with the policy forward. Like
        # Normal.sample(), actions are detached from the policy parameters.
        actions = (mean + std * torch.randn_like(mean)).detach()
        logp = (-(actions - mean).square() / (2 * std.square()) - std.log() - math.log(math.sqrt(2 * math.pi))).sum(
            dim=-1
        )
        return actions, logp

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean(obs)


class Critic(nn.Module):
    def __init__(self, cfg: NetworkCfg, obs_dim: int) -> None:
        super().__init__()
        self.obs_normalizer = EmpiricalNormalization(obs_dim) if cfg.normalize_observations else nn.Identity()
        self.mlp = _mlp(cfg, obs_dim, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(obs)).squeeze(-1)


def build_actor(cfg: NetworkCfg, obs_dim: int, action_dim: int) -> Actor:
    return Actor(cfg, obs_dim, action_dim)


def build_critic(cfg: NetworkCfg, obs_dim: int) -> Critic:
    return Critic(cfg, obs_dim)
