# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""FastSAC Torch checkpoint to deterministic ONNX policy adapter."""

from collections.abc import Mapping

import torch
from torch import nn

from motrix_rl.deploy.api import OnnxExportRequest, OnnxModelArtifact, OnnxPolicyExporter, PolicyTensorSpec
from motrix_rl.deploy.torch_onnx import export_step_policy
from motrix_rl_builtin.fastsac.buffer import EmpiricalNormalization
from motrix_rl_builtin.fastsac.config import FastSacCfg
from motrix_rl_builtin.fastsac.networks import Actor


class FastSacOnnxExporter(OnnxPolicyExporter):
    """Restore a FastSAC actor and export its deterministic inference path."""

    def export(self, request: OnnxExportRequest) -> OnnxModelArtifact:
        algo_cfg = request.task_config.algo
        if not isinstance(algo_cfg, FastSacCfg):
            raise TypeError(f"FastSAC exporter expects FastSacCfg, got {type(algo_cfg).__name__}")

        checkpoint = torch.load(request.checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"FastSAC checkpoint must be a mapping: {request.checkpoint}")
        actor_state = _module_state(checkpoint, "actor", request.checkpoint)
        observation_size, action_size = _actor_sizes(actor_state)

        actor_cfg = algo_cfg.agent
        actor = Actor(
            n_obs=observation_size,
            n_act=action_size,
            hidden_dim=actor_cfg.actor_hidden_dim,
            log_std_max=actor_cfg.log_std_max,
            log_std_min=actor_cfg.log_std_min,
            use_tanh=actor_cfg.use_tanh,
            use_layer_norm=actor_cfg.use_layer_norm,
            device="cpu",
        )
        actor.load_state_dict(actor_state, strict=True)
        actor.eval()

        if actor_cfg.obs_normalization:
            normalizer = EmpiricalNormalization(shape=observation_size, device="cpu")
            normalizer.load_state_dict(_module_state(checkpoint, "obs_normalizer", request.checkpoint), strict=True)
            normalizer.eval()
        else:
            normalizer_state = _module_state(checkpoint, "obs_normalizer", request.checkpoint)
            if normalizer_state:
                raise ValueError("FastSAC checkpoint has observation normalizer state while obs_normalization=false")
            normalizer = nn.Identity()

        policy = _DeterministicPolicy(actor, normalizer, observation_size, action_size).eval()
        return export_step_policy(policy, request, source="motrix/torch/fastsac")


class _DeterministicPolicy(nn.Module):
    """Actor mean with the trained observation normalizer baked in."""

    def __init__(
        self,
        actor: Actor,
        normalizer: EmpiricalNormalization | nn.Identity,
        observation_size: int,
        action_size: int,
    ) -> None:
        super().__init__()
        self.actor = actor
        self.normalizer = normalizer
        self.observation_size = observation_size
        self.action_size = action_size

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if isinstance(self.normalizer, EmpiricalNormalization):
            observations = self.normalizer(observations, update=False)
        actions, _, _ = self.actor(observations)
        return actions

    def export_inputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (PolicyTensorSpec(name="obs", shape=(None, self.observation_size), dtype="float32"),)

    def export_outputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (PolicyTensorSpec(name="actions", shape=(None, self.action_size), dtype="float32"),)

    def export_forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (self(observations),)


def _module_state(checkpoint: Mapping, name: str, path) -> Mapping:
    state = checkpoint.get(name)
    if not isinstance(state, Mapping):
        raise ValueError(f"FastSAC checkpoint has no {name!r} state_dict: {path}")
    return state


def _actor_sizes(actor_state: Mapping) -> tuple[int, int]:
    first_weight = actor_state.get("net.0.weight")
    output_bias = actor_state.get("fc_mu.bias")
    if getattr(first_weight, "ndim", None) != 2 or getattr(output_bias, "ndim", None) != 1:
        raise ValueError("FastSAC actor state_dict has invalid input or output layer weights")
    return int(first_weight.shape[1]), int(output_bias.shape[0])
