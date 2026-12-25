# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""APPO checkpoint to the shared one-step ONNX pipeline."""

from collections.abc import Mapping

import torch

from motrix_rl.deploy.api import OnnxExportRequest, OnnxModelArtifact, OnnxPolicyExporter
from motrix_rl.deploy.torch_onnx import export_step_policy
from motrix_rl_appo.config import AppoCfg
from motrix_rl_appo.networks import actor_class, build_actor


class AppoOnnxExporter(OnnxPolicyExporter):
    """Export the deterministic actor step declared by the actor itself."""

    def export(self, request: OnnxExportRequest) -> OnnxModelArtifact:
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
        observation_size, action_size = actor_class(cfg.actor).sizes_from_state(cfg.actor, actor_state)
        actor = build_actor(cfg.actor, observation_size, action_size)
        try:
            actor.load_state_dict(actor_state, strict=True)
        except RuntimeError as error:
            raise ValueError(
                f"APPO actor checkpoint does not match actor configuration: {request.checkpoint}: {error}"
            ) from error
        actor.eval()
        metadata = {"hidden_dim": str(actor.memory_size)} if actor.is_recurrent else None
        return export_step_policy(actor, request, source="motrix/torch/appo", metadata=metadata)
