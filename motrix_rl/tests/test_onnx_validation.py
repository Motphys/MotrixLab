# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import io

import numpy as np
import pytest

from motrix_rl.config import OnnxParityConfig
from motrix_rl.deploy.api import OnnxExportReport, OnnxParityMetrics, PolicyTensorSpec
from motrix_rl.deploy.onnx_validation import validate_onnx_policy

OBS = PolicyTensorSpec("obs", (None, 5), "float32")
ACTION = PolicyTensorSpec("actions", (None, 2), "float32")
MEMORY = PolicyTensorSpec("hidden", (None, 3), "float32")
NEXT_MEMORY = PolicyTensorSpec("next_hidden", (None, 3), "float32")


def _model(memory_width: int = 3) -> bytes:
    torch = pytest.importorskip("torch")

    class Step(torch.nn.Module):
        def forward(self, obs, hidden):
            return obs[:, :2], hidden[:, :memory_width] * 0.5

    buffer = io.BytesIO()
    torch.onnx.export(
        Step(),
        (torch.zeros(1, 5), torch.zeros(1, 3)),
        buffer,
        input_names=["obs", "hidden"],
        output_names=["actions", "next_hidden"],
        dynamic_axes={name: {0: "batch"} for name in ("obs", "hidden", "actions", "next_hidden")},
        dynamo=False,
    )
    return buffer.getvalue()


def _reference(observations: np.ndarray, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return observations[:, :2], states * 0.5


def _validate(model: bytes, *, outputs=(ACTION, NEXT_MEMORY)) -> OnnxExportReport:
    return validate_onnx_policy(
        model,
        _reference,
        inputs=(OBS, MEMORY),
        outputs=outputs,
        config=OnnxParityConfig(seed=5, samples=16),
        source="test/step",
    )


def test_every_declared_tensor_is_checked_and_reported() -> None:
    report = _validate(_model())

    assert report.input_spec == OBS and report.output_spec == ACTION
    assert report.extra_inputs == (MEMORY,) and report.extra_outputs == (NEXT_MEMORY,)
    assert report.parity.max_abs_error == 0
    assert [parity.max_abs_error for parity in report.extra_parity] == [0]


def test_tensor_count_must_match_the_declaration() -> None:
    with pytest.raises(ValueError, match="requires 1 ONNX input\\(s\\) and 1 output\\(s\\), got 2 and 2"):
        validate_onnx_policy(
            _model(),
            lambda obs: obs[:, :2],
            inputs=(OBS,),
            outputs=(ACTION,),
            config=OnnxParityConfig(seed=5, samples=16),
            source="test/step",
        )


def test_tensor_shape_must_match_the_declaration() -> None:
    with pytest.raises(ValueError, match="'next_hidden' must be float32 \\(None, 3\\), got float32 \\(None, 1\\)"):
        _validate(_model(memory_width=1))


def test_reference_must_return_one_array_per_output() -> None:
    with pytest.raises(ValueError, match="reference returned 1 output\\(s\\) for 2 declared output\\(s\\)"):
        validate_onnx_policy(
            _model(),
            lambda obs, hidden: obs[:, :2],
            inputs=(OBS, MEMORY),
            outputs=(ACTION, NEXT_MEMORY),
            config=OnnxParityConfig(seed=5, samples=16),
            source="test/step",
        )


def test_report_rejects_extra_outputs_without_parity() -> None:
    parity = OnnxParityMetrics(samples=1, max_abs_error=0.0, max_rel_error=0.0)
    with pytest.raises(ValueError, match="every extra output needs one parity entry"):
        OnnxExportReport(input_spec=OBS, output_spec=ACTION, parity=parity, extra_outputs=(NEXT_MEMORY,))


def test_tensor_names_must_match_the_declaration() -> None:
    torch = pytest.importorskip("torch")

    class Renamed(torch.nn.Module):
        def forward(self, obs, hidden):
            return obs[:, :2], hidden * 0.5

    buffer = io.BytesIO()
    torch.onnx.export(
        Renamed(),
        (torch.zeros(1, 5), torch.zeros(1, 3)),
        buffer,
        input_names=["observation", "hidden"],
        output_names=["actions", "state"],
        dynamic_axes={name: {0: "batch"} for name in ("observation", "hidden", "actions", "state")},
        dynamo=False,
    )

    with pytest.raises(ValueError, match="must be named 'obs', got 'observation'"):
        _validate(buffer.getvalue())
    with pytest.raises(ValueError, match="'next_hidden'"):
        validate_onnx_policy(
            _model_renamed_output(),
            _reference,
            inputs=(OBS, MEMORY),
            outputs=(ACTION, NEXT_MEMORY),
            config=OnnxParityConfig(seed=5, samples=16),
            source="test/step",
        )


def _model_renamed_output() -> bytes:
    torch = pytest.importorskip("torch")

    class Renamed(torch.nn.Module):
        def forward(self, obs, hidden):
            return obs[:, :2], hidden * 0.5

    buffer = io.BytesIO()
    torch.onnx.export(
        Renamed(),
        (torch.zeros(1, 5), torch.zeros(1, 3)),
        buffer,
        input_names=["obs", "hidden"],
        output_names=["actions", "state"],
        dynamic_axes={name: {0: "batch"} for name in ("obs", "hidden", "actions", "state")},
        dynamo=False,
    )
    return buffer.getvalue()
