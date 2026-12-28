# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""The JSON printed by ``mxlab export-onnx`` reports every tensor of the step."""

from pathlib import Path

from motrix_rl.commands.export_onnx import _summary
from motrix_rl.deploy.api import OnnxExportReport, OnnxExportResult, OnnxParityMetrics, PolicyTensorSpec

OBS = PolicyTensorSpec("obs", (None, 3), "float32")
ACTIONS = PolicyTensorSpec("actions", (None, 2), "float32")
HIDDEN = PolicyTensorSpec("hidden", (None, 4), "float32")
NEXT_HIDDEN = PolicyTensorSpec("next_hidden", (None, 4), "float32")


def _report(**extra: object) -> OnnxExportReport:
    return OnnxExportReport(
        input_spec=OBS,
        output_spec=ACTIONS,
        parity=OnnxParityMetrics(samples=8, max_abs_error=1e-6, max_rel_error=2e-6),
        **extra,  # type: ignore[arg-type]
    )


def _tensor(spec: PolicyTensorSpec) -> dict[str, object]:
    return {"name": spec.name, "shape": spec.shape, "dtype": spec.dtype}


def test_summary_of_a_stateless_policy_keeps_the_published_keys() -> None:
    summary = _summary(OnnxExportResult(path=Path("policy.onnx"), report=_report()))

    assert summary == {
        "output": "policy.onnx",
        "input": _tensor(OBS),
        "output_tensor": _tensor(ACTIONS),
        "validation_samples": 8,
        "max_abs_error": 1e-6,
        "max_rel_error": 2e-6,
    }


def test_summary_lists_each_extra_output_with_its_own_parity() -> None:
    memory_parity = OnnxParityMetrics(samples=8, max_abs_error=3e-7, max_rel_error=4e-7)
    summary = _summary(
        OnnxExportResult(
            path=Path("policy.onnx"),
            report=_report(
                extra_inputs=(HIDDEN,),
                extra_outputs=(NEXT_HIDDEN,),
                extra_parity=(memory_parity,),
            ),
        )
    )

    assert summary["extra_inputs"] == [_tensor(HIDDEN)]
    assert summary["extra_outputs"] == [{**_tensor(NEXT_HIDDEN), "max_abs_error": 3e-7, "max_rel_error": 4e-7}]
    assert summary["max_abs_error"] == 1e-6
