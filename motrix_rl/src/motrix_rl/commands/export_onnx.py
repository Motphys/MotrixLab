# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Export a metadata-backed MotrixLab policy to ONNX."""

import json

import hydra
from omegaconf import DictConfig

from motrix_rl.cli import run_cli, to_typed_config
from motrix_rl.config import OnnxExportConfig
from motrix_rl.deploy import OnnxExportResult, export_onnx
from motrix_rl.deploy.api import PolicyTensorSpec


def run(cfg: OnnxExportConfig) -> None:
    """Export one metadata-backed run and print its persisted report."""
    result = export_onnx(
        cfg.run_dir,
        cfg.output,
        opset=cfg.opset,
        validation_seed=cfg.parity.seed,
        validation_samples=cfg.parity.samples,
        atol=cfg.parity.atol,
        rtol=cfg.parity.rtol,
    )
    print(json.dumps(_summary(result), indent=2, sort_keys=True))


def _summary(result: OnnxExportResult) -> dict[str, object]:
    report = result.report
    summary: dict[str, object] = {
        "output": str(result.path),
        "input": _tensor(report.input_spec),
        "output_tensor": _tensor(report.output_spec),
        "validation_samples": report.parity.samples,
        "max_abs_error": report.parity.max_abs_error,
        "max_rel_error": report.parity.max_rel_error,
    }
    if report.extra_outputs:
        summary["extra_inputs"] = [_tensor(spec) for spec in report.extra_inputs]
        summary["extra_outputs"] = [
            {**_tensor(spec), "max_abs_error": parity.max_abs_error, "max_rel_error": parity.max_rel_error}
            for spec, parity in zip(report.extra_outputs, report.extra_parity, strict=True)
        ]
    return summary


def _tensor(spec: PolicyTensorSpec) -> dict[str, object]:
    return {"name": spec.name, "shape": spec.shape, "dtype": spec.dtype}


@hydra.main(version_base=None, config_path="pkg://motrix_rl.configs", config_name="export_onnx")
def _hydra_main(cfg: DictConfig) -> None:
    run(to_typed_config(cfg, OnnxExportConfig))


def main() -> None:
    run_cli(_hydra_main)
