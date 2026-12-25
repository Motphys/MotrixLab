# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""APPO checkpoint to deterministic ONNX policy adapter."""

import io
from collections.abc import Mapping

import numpy as np
import torch

from motrix_rl.deploy.api import OnnxExportRequest, OnnxModelArtifact, OnnxPolicyExporter
from motrix_rl.deploy.onnx_validation import validate_onnx_policy
from motrix_rl_appo.config import AppoCfg
from motrix_rl_appo.networks import build_actor


class AppoOnnxExporter(OnnxPolicyExporter):
    """Export the playback actor mean, including its observation normalization."""

    def export(self, request: OnnxExportRequest) -> OnnxModelArtifact:
        try:
            import onnx
        except ImportError as error:
            raise RuntimeError(
                "APPO ONNX export requires onnx; restore the default environment with sh install.sh"
            ) from error

        cfg = request.task_config.algo
        if not isinstance(cfg, AppoCfg):
            raise TypeError(f"APPO exporter expects AppoCfg, got {type(cfg).__name__}")

        # Training checkpoints contain Python/NumPy RNG state, just like playback
        # and warm resume. Only load trusted training artifacts.
        checkpoint = torch.load(request.checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("learner"), Mapping):
            raise ValueError(f"APPO checkpoint has no learner mapping: {request.checkpoint}")
        actor_state = checkpoint["learner"].get("actor")
        if not isinstance(actor_state, Mapping):
            raise ValueError(f"APPO checkpoint has no learner actor state_dict: {request.checkpoint}")
        first_weight = actor_state.get("mlp.0.weight")
        output_weight = actor_state.get(f"mlp.{2 * len(cfg.actor.hidden_dims)}.weight")
        heads = 2 if cfg.actor.state_dependent_std else 1
        if (
            not isinstance(first_weight, torch.Tensor)
            or first_weight.ndim != 2
            or first_weight.shape[1] == 0
            or not isinstance(output_weight, torch.Tensor)
            or output_weight.ndim != 2
            or output_weight.shape[0] == 0
            or output_weight.shape[0] % heads
        ):
            raise ValueError("APPO actor state_dict has invalid input or output layer weights for this configuration")
        observation_size, action_size = int(first_weight.shape[1]), int(output_weight.shape[0]) // heads
        actor = build_actor(cfg.actor, observation_size, action_size)
        try:
            actor.load_state_dict(actor_state, strict=True)
        except RuntimeError as error:
            raise ValueError(
                f"APPO actor checkpoint does not match actor configuration: {request.checkpoint}: {error}"
            ) from error
        actor.eval()

        buffer = io.BytesIO()
        torch.onnx.export(
            actor,
            torch.zeros(1, observation_size, dtype=torch.float32),
            buffer,
            export_params=True,
            opset_version=request.opset,
            input_names=["obs"],
            output_names=["actions"],
            dynamic_axes={"obs": {0: "batch_size"}, "actions": {0: "batch_size"}},
            dynamo=False,
        )
        model = onnx.load_model_from_string(buffer.getvalue())
        metadata = request.run.metadata
        onnx.helper.set_model_props(
            model,
            {
                "env_name": metadata.env_name,
                "rllib": metadata.rllib,
                "train_backend": metadata.train_backend,
                "algo": metadata.algo,
                "obs_dim": str(observation_size),
                "action_dim": str(action_size),
                "source_checkpoint": str(request.checkpoint),
            },
        )
        onnx.checker.check_model(model)
        model_bytes = model.SerializeToString()

        def reference(observations: np.ndarray) -> np.ndarray:
            with torch.inference_mode():
                return actor.mean(torch.from_numpy(observations)).numpy()

        report = validate_onnx_policy(
            model_bytes,
            reference,
            observation_size=observation_size,
            action_size=action_size,
            config=request.parity,
            source="motrix/torch/appo",
        )
        return OnnxModelArtifact(model_bytes=model_bytes, report=report)
