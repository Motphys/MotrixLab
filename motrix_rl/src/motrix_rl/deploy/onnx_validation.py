# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared ONNX Runtime parity validation for a declared tensor contract."""

from collections.abc import Callable, Sequence

import numpy as np

from motrix_rl.config import OnnxParityConfig
from motrix_rl.deploy.api import OnnxExportReport, OnnxParityMetrics, PolicyTensorSpec


def validate_onnx_policy(
    model: bytes,
    reference: Callable[..., np.ndarray | Sequence[np.ndarray]],
    *,
    inputs: Sequence[PolicyTensorSpec],
    outputs: Sequence[PolicyTensorSpec],
    config: OnnxParityConfig,
    source: str,
) -> OnnxExportReport:
    """Check one model against ``reference(*inputs)`` tensor by tensor.

    The model must expose exactly ``inputs`` then ``outputs``, by name, in order
    and all ``float32``. Every sample of every input is drawn from the standard normal
    distribution, except that the first sample is all zero so the origin is
    covered too. The first output is the action and fills the primary report;
    the remaining outputs are reported as extra outputs.
    """
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError("ONNX validation requires the 'motrix-rl[onnx]' extra") from error

    if not inputs or not outputs:
        raise ValueError(f"{source} export declares no input or output tensors")
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    actual_inputs, actual_outputs = session.get_inputs(), session.get_outputs()
    if len(actual_inputs) != len(inputs) or len(actual_outputs) != len(outputs):
        raise ValueError(
            f"{source} exporter requires {len(inputs)} ONNX input(s) and {len(outputs)} output(s), "
            f"got {len(actual_inputs)} and {len(actual_outputs)}"
        )
    specs = [*inputs, *outputs]
    for declared, value in zip(specs, [*actual_inputs, *actual_outputs], strict=True):
        actual = _tensor_spec(value)
        if actual.name != declared.name:
            raise ValueError(f"{source} ONNX tensor must be named {declared.name!r}, got {actual.name!r}")
        if actual.shape != declared.shape or actual.dtype != declared.dtype:
            raise ValueError(
                f"{source} ONNX tensor {declared.name!r} must be {declared.dtype} {declared.shape}, "
                f"got {actual.dtype} {actual.shape}"
            )

    generator = np.random.default_rng(config.seed)
    feeds = {}
    for spec in inputs:
        values = generator.standard_normal((config.samples, *spec.shape[1:]), dtype=np.float32)
        values[0].fill(0.0)
        feeds[spec.name] = values
    expected = reference(*(feeds[spec.name] for spec in inputs))
    if isinstance(expected, np.ndarray):
        expected = (expected,)
    if len(expected) != len(outputs):
        raise ValueError(f"{source} reference returned {len(expected)} output(s) for {len(outputs)} declared output(s)")
    actual_values = session.run([spec.name for spec in outputs], feeds)

    parities = tuple(
        _parity(source, spec.name, np.asarray(actual), np.asarray(wanted), (config.samples, *spec.shape[1:]), config)
        for spec, wanted, actual in zip(outputs, expected, actual_values, strict=True)
    )
    return OnnxExportReport(
        input_spec=inputs[0],
        output_spec=outputs[0],
        parity=parities[0],
        extra_inputs=tuple(inputs[1:]),
        extra_outputs=tuple(outputs[1:]),
        extra_parity=parities[1:],
    )


def _parity(
    source: str, name: str, actual: np.ndarray, expected: np.ndarray, shape: tuple[int, ...], config: OnnxParityConfig
) -> OnnxParityMetrics:
    if expected.shape != shape:
        raise ValueError(f"{source} reference output {name!r} shape must be {shape}, got {expected.shape}")
    if actual.shape != shape:
        raise ValueError(f"{source} ONNX output {name!r} shape must be {shape}, got {actual.shape}")
    if not np.all(np.isfinite(expected)):
        raise ValueError(f"{source} reference output {name!r} contains NaN or Inf")
    if not np.all(np.isfinite(actual)):
        raise ValueError(f"{source} ONNX output {name!r} contains NaN or Inf")

    difference = np.abs(actual - expected)
    max_abs_error = float(difference.max(initial=0.0))
    relative = difference / np.maximum(np.abs(expected), np.float32(1e-12))
    max_rel_error = float(relative.max(initial=0.0))
    if not np.allclose(actual, expected, atol=config.atol, rtol=config.rtol):
        raise ValueError(
            f"{source}/ONNX parity failed for {name!r}: max_abs_error={max_abs_error:.8g}, "
            f"max_rel_error={max_rel_error:.8g}, atol={config.atol}, rtol={config.rtol}"
        )
    return OnnxParityMetrics(samples=config.samples, max_abs_error=max_abs_error, max_rel_error=max_rel_error)


def _tensor_spec(value) -> PolicyTensorSpec:
    shape = tuple(dimension if isinstance(dimension, int) else None for dimension in value.shape)
    dtype = {"tensor(float)": "float32"}.get(value.type, value.type)
    if not value.name:
        raise ValueError("ONNX tensor names must be non-empty")
    return PolicyTensorSpec(name=value.name, shape=shape, dtype=dtype)
