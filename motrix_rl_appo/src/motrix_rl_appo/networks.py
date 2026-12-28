# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Gaussian policy, scalar value network and explicit pooled observation stats."""

import math
from collections.abc import Mapping

import torch
from torch import nn

from motrix_rl.deploy.api import PolicyTensorSpec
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
    """Feed-forward Gaussian policy: one observation in, action mean and scale out."""

    is_recurrent: bool = False
    memory_size: int = 0

    def __init__(self, cfg: NetworkCfg, obs_dim: int, action_dim: int, *, feature_dim: int | None = None) -> None:
        super().__init__()
        self.obs_normalizer = EmpiricalNormalization(obs_dim) if cfg.normalize_observations else nn.Identity()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.state_dependent_std = cfg.state_dependent_std
        self.std_type = cfg.std_type
        self.project_log_std = cfg.std_range is not None
        low, high = cfg.std_range or (math.exp(-20.0), math.exp(2.0))
        self.scale_min, self.scale_max = (math.log(low), math.log(high)) if cfg.std_type == "log" else (low, high)
        initial = math.log(cfg.init_noise_std) if cfg.std_type == "log" else float(cfg.init_noise_std)
        # Subclasses that transform the observation before the head pass its width here.
        self.mlp = _mlp(cfg, feature_dim or obs_dim, 2 * action_dim if self.state_dependent_std else action_dim)
        if self.state_dependent_std:
            # Start with identical exploration for all observations, then learn the scale head.
            nn.init.zeros_(self.mlp[-1].weight[action_dim:])
            nn.init.constant_(self.mlp[-1].bias[action_dim:], initial)
        elif self.std_type == "log":
            self.log_std = nn.Parameter(torch.full((action_dim,), initial))
        else:
            self.std = nn.Parameter(torch.full((action_dim,), initial))

    def _head(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.mlp(features)
        if self.state_dependent_std:
            # Slicing (not chunking) keeps the action width static in exported graphs.
            mean, scale = output[..., : self.action_dim], output[..., self.action_dim :]
        else:
            mean = output
            scale = self.log_std if self.std_type == "log" else self.std
        scale = scale.clamp(self.scale_min, self.scale_max)
        return mean, scale.exp() if self.std_type == "log" else scale

    def distribution_params(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mean and broadcastable standard deviation in a single forward pass."""
        return self._head(self.obs_normalizer(obs))

    @torch.no_grad()
    def project_std(self) -> None:
        # Keep standalone parameters inside clamp's gradient support after Adam steps.
        if not self.state_dependent_std:
            if self.std_type == "scalar":
                self.std.clamp_(self.scale_min, self.scale_max)
            elif self.project_log_std:
                self.log_std.clamp_(self.scale_min, self.scale_max)

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        # Slice the head directly so export keeps a static action dimension.
        output = self.mlp(self.obs_normalizer(obs))
        return output[..., : self.action_dim] if self.state_dependent_std else output

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self.distribution_params(obs)
        actions, logp = self._sample(mean, std)
        return actions, logp, mean

    def _sample(self, mean: torch.Tensor, std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Explicit tensor sampling can fuse with the policy forward. Like
        # Normal.sample(), actions are detached from the policy parameters.
        actions = (mean + std * torch.randn_like(mean)).detach()
        logp = (-(actions - mean).square() / (2 * std.square()) - std.log() - math.log(math.sqrt(2 * math.pi))).sum(
            dim=-1
        )
        return actions, logp

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mean(obs)

    def export_inputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (PolicyTensorSpec(name="obs", shape=(None, self.obs_dim), dtype="float32"),)

    def export_outputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (PolicyTensorSpec(name="actions", shape=(None, self.action_dim), dtype="float32"),)

    def export_forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (self.mean(inputs[0]),)

    @classmethod
    def sizes_from_state(cls, cfg: NetworkCfg, state: Mapping[str, torch.Tensor]) -> tuple[int, int]:
        """Read the observation and action widths of an actor from its saved weights.

        The observation enters through the first MLP layer. Linear weights are
        stored as ``[outputs, inputs]``.
        """
        first_weight = state.get("mlp.0.weight")
        output_weight = state.get(f"mlp.{2 * len(cfg.hidden_dims)}.weight")
        heads = 2 if cfg.state_dependent_std else 1
        action_size, observation_size = _rows(output_weight), _columns(first_weight)
        if not observation_size or not action_size or action_size % heads:
            raise ValueError("APPO actor state_dict has invalid input or output layer weights for this configuration")
        return observation_size, action_size // heads


_MEMORY_REQUIRED = "RecurrentActor needs the memory: use mean_step, sample_step or sequence_params"


class RecurrentActor(Actor):
    """GRU in front of the head; every step carries an explicit memory."""

    is_recurrent: bool = True

    def __init__(self, cfg: NetworkCfg, obs_dim: int, action_dim: int) -> None:
        if cfg.gru_hidden_dim <= 0:
            raise ValueError("RecurrentActor requires a positive gru_hidden_dim")
        super().__init__(cfg, obs_dim, action_dim, feature_dim=cfg.gru_hidden_dim)
        self.memory_size = cfg.gru_hidden_dim
        self.gru = nn.GRU(obs_dim, cfg.gru_hidden_dim)

    # The memory-free entry points of the feed-forward actor do not apply here.
    def distribution_params(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise ValueError(_MEMORY_REQUIRED)

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        raise ValueError(_MEMORY_REQUIRED)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise ValueError(_MEMORY_REQUIRED)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raise ValueError(_MEMORY_REQUIRED)

    def _step(self, obs: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, state = self.gru(self.obs_normalizer(obs).unsqueeze(0), hidden.unsqueeze(0))
        mean, std = self._head(state[0])
        return mean, std, state[0]

    def mean_step(self, obs: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Consume one observation per lane. The caller owns and resets the returned memory."""
        mean, _, next_hidden = self._step(obs, hidden)
        return mean, next_hidden

    def sample_step(
        self, obs: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std, next_hidden = self._step(obs, hidden)
        actions, logp = self._sample(mean, std)
        return actions, logp, next_hidden, mean

    def sequence_params(
        self, obs: torch.Tensor, hidden: torch.Tensor, dones: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll [time, lanes, features]; done[t] cuts memory and gradients before obs[t+1].

        The standard deviation expands to the mean shape so sequence and
        feed-forward objectives share one layout.
        """
        steps, lanes = dones.shape
        if obs.is_cuda and not torch.is_grad_enabled() and lanes > 512:
            # Bound snapshot workspace without changing the temporal extent of
            # cuDNN calls. Single-step calls can use different TF32 kernels.
            masks = dones.split(512, dim=1)
            counts = torch.stack([mask[:-1].sum() for mask in masks]).tolist()
            means, stds = [], []
            for x, h, mask, count in zip(obs.split(512, dim=1), hidden.split(512), masks, counts, strict=True):
                # Reuse fixed-capacity packing to avoid a new allocation size per
                # reset count. Overflow uses the regular dense-reset path below.
                replay = self.graph_sequence_params if count <= h.shape[0] else self.sequence_params
                mean, std = replay(x, h, mask)
                means.append(mean)
                stds.append(std)
            return torch.cat(means, dim=1), torch.cat(stds, dim=1)

        inputs = self.obs_normalizer(obs)
        # Each boundary creates a new sequence, starting immediately after the terminal action.
        times, envs = dones[:-1].nonzero(as_tuple=True)
        if not times.numel():
            states, _ = self.gru(inputs, hidden.unsqueeze(0))
        elif times.numel() > lanes:
            # Dense resets would make padding quadratic in the rollout length.
            # Split time instead, keeping the graph connected on continuing lanes.
            outputs = []
            start = 0
            for end in (times.unique() + 1).tolist() + [steps]:
                segment, _ = self.gru(inputs[start:end], hidden.unsqueeze(0))
                outputs.append(segment)
                hidden = segment[-1].masked_fill(dones[end - 1, :, None], 0.0)
                start = end
            states = torch.cat(outputs)
        else:
            states = self._packed_states(inputs, hidden, times, envs)
        mean, std = self._head(states)
        return mean, std.expand_as(mean)

    def graph_sequence_params(
        self, obs: torch.Tensor, hidden: torch.Tensor, dones: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replay at most one extra sequence per lane on average (checked before capture/replay)."""
        lanes = dones.shape[1]
        resets = torch.nonzero_static(dones[:-1], size=lanes, fill_value=-1)
        times, envs = resets.unbind(1)
        states = self._packed_states(self.obs_normalizer(obs), hidden, times, envs)
        mean, std = self._head(states)
        return mean, std.expand_as(mean)

    def _packed_states(
        self, inputs: torch.Tensor, hidden: torch.Tensor, times: torch.Tensor, envs: torch.Tensor
    ) -> torch.Tensor:
        steps, lanes = inputs.shape[:2]
        starts = torch.cat((times.new_zeros(lanes), times + 1))
        columns = torch.cat((torch.arange(lanes, device=inputs.device), envs))
        t = torch.arange(steps, device=inputs.device)[:, None]
        padded = inputs[(starts + t).clamp_max(steps - 1), columns]
        initial = torch.cat((hidden, hidden.new_zeros(times.numel(), hidden.shape[-1])))
        packed, _ = self.gru(padded, initial.unsqueeze(0))
        # Sequence IDs increase in time order. Route unused (-1, -1) entries
        # to a scratch row after the last step, never to an actual lane.
        sequence = times.new_zeros((steps + 1, lanes))
        sequence[0] = columns[:lanes]
        rows = torch.where(times < 0, steps, times + 1)
        destinations = torch.where(times < 0, columns[: times.numel()], envs)
        sequence[rows, destinations] = torch.arange(lanes, len(columns), device=inputs.device)
        sequence = sequence[:-1].cummax(0).values
        return packed[t - starts[sequence], sequence]

    def export_inputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (
            PolicyTensorSpec(name="obs", shape=(None, self.obs_dim), dtype="float32"),
            PolicyTensorSpec(name="hidden", shape=(None, self.memory_size), dtype="float32"),
        )

    def export_outputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (
            PolicyTensorSpec(name="actions", shape=(None, self.action_dim), dtype="float32"),
            PolicyTensorSpec(name="next_hidden", shape=(None, self.memory_size), dtype="float32"),
        )

    def export_forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.mean_step(inputs[0], inputs[1])

    @classmethod
    def sizes_from_state(cls, cfg: NetworkCfg, state: Mapping[str, torch.Tensor]) -> tuple[int, int]:
        """The observation enters through the GRU; the MLP then consumes the memory."""
        memory_size, action_size = super().sizes_from_state(cfg, state)
        gru_weight = state.get("gru.weight_ih_l0")
        observation_size = _columns(gru_weight)
        if _rows(gru_weight) != 3 * cfg.gru_hidden_dim or memory_size != cfg.gru_hidden_dim or not observation_size:
            raise ValueError("APPO actor state_dict has an invalid GRU for this configuration")
        return observation_size, action_size


class Critic(nn.Module):
    def __init__(self, cfg: NetworkCfg, obs_dim: int) -> None:
        super().__init__()
        self.obs_normalizer = EmpiricalNormalization(obs_dim) if cfg.normalize_observations else nn.Identity()
        self.mlp = _mlp(cfg, obs_dim, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(obs)).squeeze(-1)


def _rows(value: torch.Tensor) -> int | None:
    """Output count of a rank-2 weight, or ``None`` if it is not one."""
    return int(value.shape[0]) if isinstance(value, torch.Tensor) and value.ndim == 2 else None


def _columns(value: torch.Tensor) -> int | None:
    """Input count of a rank-2 weight, or ``None`` if it is not one."""
    return int(value.shape[1]) if isinstance(value, torch.Tensor) and value.ndim == 2 else None


def actor_class(cfg: NetworkCfg) -> type[Actor]:
    """Map a network configuration to its actor class; the only place shapes are selected."""
    return RecurrentActor if cfg.gru_hidden_dim else Actor


def build_actor(cfg: NetworkCfg, obs_dim: int, action_dim: int) -> Actor:
    return actor_class(cfg)(cfg, obs_dim, action_dim)


def build_critic(cfg: NetworkCfg, obs_dim: int) -> Critic:
    return Critic(cfg, obs_dim)
