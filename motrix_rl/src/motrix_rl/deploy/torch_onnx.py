# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared Torch-to-ONNX pipeline for one-step policies.

This module imports Torch and ONNX inside its functions only, so importing
``motrix_rl.deploy`` stays free of optional export dependencies.
"""

from collections.abc import Mapping

from motrix_rl.deploy.api import OnnxExportRequest, OnnxModelArtifact, OnnxStepPolicy, PolicyTensorSpec
from motrix_rl.deploy.onnx_validation import validate_onnx_policy

_ONNX_EXPORT_ERROR = "ONNX export requires onnx; restore the default environment with sh install.sh"


def export_step_policy(
    policy: OnnxStepPolicy,
    request: OnnxExportRequest,
    *,
    source: str,
    metadata: Mapping[str, str] | None = None,
) -> OnnxModelArtifact:
    """Export ``policy`` as one ONNX step and validate it against ``export_forward``.

    Input and output names, order and shapes come from the policy. Every tensor
    keeps a dynamic leading batch dimension.
    """
    try:
        import io

        import onnx
        import torch
    except ImportError as error:
        raise RuntimeError(_ONNX_EXPORT_ERROR) from error

    if not isinstance(policy, torch.nn.Module):
        raise TypeError(
            "export_step_policy requires a torch.nn.Module so weights become ONNX initializers, "
            f"got {type(policy).__name__}"
        )

    class Step(torch.nn.Module):
        # Registering the policy as a submodule keeps its weights as ONNX initializers.
        def __init__(self) -> None:
            super().__init__()
            self.policy = policy

        def forward(self, *inputs):
            return self.policy.export_forward(*inputs)

    inputs, outputs = policy.export_inputs(), policy.export_outputs()
    example = tuple(torch.zeros((1, *spec.shape[1:]), dtype=torch.float32) for spec in inputs)
    buffer = io.BytesIO()
    torch.onnx.export(
        Step().eval(),
        example,
        buffer,
        export_params=True,
        opset_version=request.opset,
        input_names=[spec.name for spec in inputs],
        output_names=[spec.name for spec in outputs],
        dynamic_axes={spec.name: {0: "batch_size"} for spec in (*inputs, *outputs)},
        dynamo=False,
    )
    model = onnx.load_model_from_string(buffer.getvalue())
    onnx.helper.set_model_props(
        model,
        {**policy_metadata(request, inputs, outputs), **(metadata or {})},
    )
    onnx.checker.check_model(model)
    model_bytes = model.SerializeToString()

    def reference(*arrays):
        with torch.inference_mode():
            return tuple(
                value.numpy() for value in policy.export_forward(*(torch.from_numpy(array) for array in arrays))
            )

    report = validate_onnx_policy(
        model_bytes, reference, inputs=inputs, outputs=outputs, config=request.parity, source=source
    )
    return OnnxModelArtifact(model_bytes=model_bytes, report=report)


def policy_metadata(
    request: OnnxExportRequest,
    inputs: tuple[PolicyTensorSpec, ...],
    outputs: tuple[PolicyTensorSpec, ...],
) -> dict[str, str]:
    """Run identity and action-relevant widths that every exported policy carries."""
    run = request.run.metadata
    return {
        "env_name": run.env_name,
        "rllib": run.rllib,
        "train_backend": run.train_backend,
        "algo": run.algo,
        "obs_dim": str(inputs[0].shape[1]),
        "action_dim": str(outputs[0].shape[1]),
        "source_checkpoint": str(request.checkpoint),
    }
