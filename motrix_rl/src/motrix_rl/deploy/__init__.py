# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Training-side policy deployment integration."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from motrix_deploy.profile import DeploymentProfile
from motrix_rl.config import OnnxParityConfig
from motrix_rl.deploy.api import (
    DeploymentExportResult,
    OnnxExportReport,
    OnnxExportRequest,
    OnnxExportResult,
    OnnxModelArtifact,
    OnnxParityMetrics,
    OnnxPolicyExporter,
    PolicyTensorSpec,
    SourceRolloutResult,
)

if TYPE_CHECKING:
    from motrix_env_core.registry import EnvBuildSpec


def export_onnx_model(
    run_dir: str | Path,
    *,
    opset: int = 18,
    validation_seed: int = 1,
    validation_samples: int = 32,
    atol: float = 1e-4,
    rtol: float = 1e-5,
) -> OnnxModelArtifact:
    """Return a validated in-memory ONNX policy without loading optional dependencies eagerly."""
    from motrix_rl.deploy.onnx import export_onnx_model as _export_onnx_model

    return _export_onnx_model(
        run_dir,
        opset=opset,
        validation_seed=validation_seed,
        validation_samples=validation_samples,
        atol=atol,
        rtol=rtol,
    )


def export_onnx(
    run_dir: str | Path,
    output: str | Path | None = None,
    *,
    opset: int = 18,
    validation_seed: int = 1,
    validation_samples: int = 32,
    atol: float = 1e-4,
    rtol: float = 1e-5,
) -> OnnxExportResult:
    """Persist a validated ONNX policy without loading optional dependencies eagerly."""
    from motrix_rl.deploy.onnx import export_onnx as _export_onnx

    return _export_onnx(
        run_dir,
        output,
        opset=opset,
        validation_seed=validation_seed,
        validation_samples=validation_samples,
        atol=atol,
        rtol=rtol,
    )


def export_deploy_run(
    run_dir: str | Path,
    output: str | Path,
    *,
    profile_builder: Callable[[str], DeploymentProfile],
    validation_seed: int = 1,
    validation_samples: int = 32,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> DeploymentExportResult:
    """Compose a metadata-backed run into a deployment artifact."""
    from motrix_rl.deploy.service import export_deploy_run as _export_deploy_run

    return _export_deploy_run(
        run_dir,
        output,
        profile_builder=profile_builder,
        validation_seed=validation_seed,
        validation_samples=validation_samples,
        atol=atol,
        rtol=rtol,
    )


def validate_motrixsim_source_rollout(
    artifact_path: str | Path,
    *,
    env_spec: EnvBuildSpec,
    steps: int,
    seed: int,
) -> SourceRolloutResult:
    """Run an optional bounded source-environment regression rollout."""
    from motrix_rl.deploy.source_rollout import validate_motrixsim_source_rollout as _validate

    return _validate(
        artifact_path,
        env_spec=env_spec,
        steps=steps,
        seed=seed,
    )


__all__ = [
    "DeploymentExportResult",
    "DeploymentProfile",
    "OnnxExportReport",
    "OnnxExportRequest",
    "OnnxExportResult",
    "OnnxModelArtifact",
    "OnnxParityConfig",
    "OnnxParityMetrics",
    "OnnxPolicyExporter",
    "PolicyTensorSpec",
    "SourceRolloutResult",
    "export_deploy_run",
    "export_onnx",
    "export_onnx_model",
    "validate_motrixsim_source_rollout",
]
