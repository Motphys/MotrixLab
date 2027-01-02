# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Torch inference for a single environment using a deployment artifact."""

from collections.abc import Callable

import torch

from motrix_deploy.artifact.io import Artifact
from motrix_deploy.errors import ValidationError
from motrix_deploy.policy import OnnxPolicy


def load_onnx_inference(artifact: Artifact) -> Callable[[torch.Tensor], torch.Tensor]:
    """Load once and map a single row of observations to one action row on the input device."""
    spec = artifact.manifest.policy
    policy = OnnxPolicy(artifact.policy_path, spec.input, spec.output)

    def infer(batch: torch.Tensor) -> torch.Tensor:
        if batch.shape != spec.input.shape:
            raise ValidationError("policy.input", str(spec.input.shape), tuple(batch.shape))
        action = policy.infer(batch[0].detach().cpu().numpy())
        # The deployment runtime returns a read-only array. Give the controller its own storage.
        return torch.tensor(action, device=batch.device).unsqueeze(0)

    return infer
