# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""RSL-RL Torch PPO ONNX exporter."""

from collections.abc import Mapping

import torch
from torch import nn

from motrix_rl.deploy.api import OnnxExportRequest, OnnxModelArtifact, OnnxPolicyExporter, PolicyTensorSpec
from motrix_rl.deploy.torch_onnx import export_step_policy
from motrix_rl_rslrl.cfg import RslrlCfg


class RslrlPpoOnnxExporter(OnnxPolicyExporter):
    """Restore an RSL-RL MLP actor and export its deterministic path."""

    def export(self, request: OnnxExportRequest) -> OnnxModelArtifact:
        try:
            from rsl_rl.models import MLPModel
            from rsl_rl.utils import resolve_callable
            from tensordict import TensorDict
        except ImportError as error:
            raise RuntimeError("RSL-RL ONNX export requires the 'motrix-rl[rslrl,onnx]' extras") from error

        algo_cfg = request.task_config.algo
        if not isinstance(algo_cfg, RslrlCfg):
            raise TypeError(f"RSL-RL exporter expects RslrlCfg, got {type(algo_cfg).__name__}")
        if algo_cfg.obs_groups.get("actor") != ["policy"]:
            raise ValueError(
                "RSL-RL ONNX export currently requires obs_groups.actor=['policy'] for a single ONNX input"
            )
        actor_config = algo_cfg.actor.to_dict()
        class_name = actor_config.pop("class_name")
        actor_class = resolve_callable(class_name)
        if not isinstance(actor_class, type) or not issubclass(actor_class, MLPModel):
            raise ValueError(f"RSL-RL ONNX export requires an MLPModel actor, got {class_name!r}")
        if actor_config.get("state_dependent_std"):
            raise ValueError("RSL-RL ONNX export does not yet support state-dependent actor standard deviation")

        checkpoint = torch.load(request.checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping) or "actor_state_dict" not in checkpoint:
            raise ValueError(f"RSL-RL checkpoint has no actor_state_dict: {request.checkpoint}")
        actor_state = checkpoint["actor_state_dict"]
        if not isinstance(actor_state, Mapping):
            raise ValueError(f"RSL-RL actor_state_dict must be a mapping: {request.checkpoint}")
        observation_size, action_size = _mlp_sizes(actor_state)

        observation = TensorDict(
            {"policy": torch.zeros(1, observation_size, dtype=torch.float32)},
            batch_size=[1],
        )
        actor = actor_class(
            observation,
            algo_cfg.obs_groups,
            "actor",
            output_dim=action_size,
            **actor_config,
        )
        actor.load_state_dict(actor_state, strict=True)
        actor.cpu().eval()
        exportable = actor.as_onnx(verbose=False).cpu().eval()
        # The graph is rsl_rl's export copy, so check that copy against the trained actor.
        sample = torch.randn(3, observation_size)
        with torch.inference_mode():
            trained = actor(TensorDict({"policy": sample}, batch_size=[3]))
        if not torch.allclose(exportable(sample), trained, atol=request.parity.atol, rtol=request.parity.rtol):
            raise ValueError("RSL-RL as_onnx() copy does not reproduce the trained actor")
        policy = _ExportablePolicy(exportable, observation_size, action_size).eval()
        return export_step_policy(policy, request, source="rslrl/torch/ppo")


class _ExportablePolicy(nn.Module):
    """``as_onnx`` copy of an RSL-RL actor: one observation tensor in, its mean out."""

    def __init__(self, model: nn.Module, observation_size: int, action_size: int) -> None:
        super().__init__()
        self.model = model
        self.observation_size = observation_size
        self.action_size = action_size

    def export_inputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (PolicyTensorSpec(name="obs", shape=(None, self.observation_size), dtype="float32"),)

    def export_outputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (PolicyTensorSpec(name="actions", shape=(None, self.action_size), dtype="float32"),)

    def export_forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (self.model(observations),)


def _mlp_sizes(actor_state: Mapping) -> tuple[int, int]:
    weights = []
    for name, value in actor_state.items():
        parts = name.split(".")
        if len(parts) == 3 and parts[0] == "mlp" and parts[1].isdigit() and parts[2] == "weight":
            weights.append((int(parts[1]), value))
    if not weights:
        raise ValueError("RSL-RL actor_state_dict has no MLP weights")
    weights.sort(key=lambda item: item[0])
    first = weights[0][1]
    last = weights[-1][1]
    if getattr(first, "ndim", None) != 2 or getattr(last, "ndim", None) != 2:
        raise ValueError("RSL-RL actor MLP weights must be rank-2 tensors")
    return int(first.shape[1]), int(last.shape[0])
