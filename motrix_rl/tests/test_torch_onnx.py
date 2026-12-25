# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""The shared ONNX pipeline depends only on the contract a policy declares."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from motrix_rl import runs
from motrix_rl.config import OnnxParityConfig, TaskConfig, TaskMeta
from motrix_rl.deploy.api import OnnxExportRequest, PolicyTensorSpec
from motrix_rl.deploy.torch_onnx import export_step_policy


@dataclass
class _Algo:
    """Any provider configuration; the pipeline never inspects it."""


def _request(tmp_path: Path) -> OnnxExportRequest:
    run = runs.create_run_context(
        env_name="step-export-test",
        rllib="motrix",
        train_backend="torch",
        algo="step",
        seed=3,
        checkpoint_format="pt",
        runs_root=tmp_path,
    )
    return OnnxExportRequest(
        run=run,
        checkpoint=run.checkpoint_dir / "checkpoint.pt",
        task_config=TaskConfig(
            task=TaskMeta(env="step-export-test", rllib="motrix", algo="step", train_backend="torch"),
            algo=_Algo(),
        ),
        parity=OnnxParityConfig(seed=7, samples=16, atol=1e-6),
    )


def _spec(name: str, width: int) -> PolicyTensorSpec:
    return PolicyTensorSpec(name=name, shape=(None, width), dtype="float32")


class _FeedForward(nn.Module):
    """The plain case: one observation in, one action out."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Linear(5, 2)

    def export_inputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (_spec("obs", 5),)

    def export_outputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (_spec("actions", 2),)

    def export_forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (torch.tanh(self.net(obs)),)


class _LstmStep(nn.Module):
    """Two state tensors in and out, which is not the recurrent shape APPO uses."""

    def __init__(self) -> None:
        super().__init__()
        self.cell = nn.LSTMCell(5, 3)
        self.net = nn.Linear(3, 2)

    def export_inputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (_spec("obs", 5), _spec("h", 3), _spec("c", 3))

    def export_outputs(self) -> tuple[PolicyTensorSpec, ...]:
        return (_spec("actions", 2), _spec("next_h", 3), _spec("next_c", 3))

    def export_forward(self, obs: torch.Tensor, h: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, ...]:
        next_h, next_c = self.cell(obs, (h, c))
        return torch.tanh(self.net(next_h)), next_h, next_c


@pytest.mark.parametrize("policy", [_FeedForward, _LstmStep])
def test_pipeline_exports_whatever_contract_the_policy_declares(tmp_path: Path, policy) -> None:
    import onnx
    import onnxruntime as ort

    policy, request = policy().eval(), _request(tmp_path)
    inputs, outputs = policy.export_inputs(), policy.export_outputs()

    artifact = export_step_policy(policy, request, source="test/step", metadata={"kind": "test"})

    model = onnx.load_model_from_string(artifact.model_bytes)
    onnx.checker.check_model(model)
    assert [value.name for value in model.graph.input] == [spec.name for spec in inputs]
    assert [value.name for value in model.graph.output] == [spec.name for spec in outputs]
    # Weights stay initializers because the policy is registered as a submodule.
    assert any(value.name.startswith("policy.") for value in model.graph.initializer)
    properties = {item.key: item.value for item in model.metadata_props}
    assert properties == {
        "env_name": "step-export-test",
        "rllib": "motrix",
        "train_backend": "torch",
        "algo": "step",
        "obs_dim": "5",
        "action_dim": "2",
        "source_checkpoint": str(request.checkpoint),
        "kind": "test",
    }
    report = artifact.report
    assert report.input_spec == inputs[0] and report.output_spec == outputs[0]
    assert report.extra_inputs == inputs[1:] and report.extra_outputs == outputs[1:]
    assert len(report.extra_parity) == len(outputs) - 1
    assert report.parity.max_abs_error < request.parity.atol
    assert all(parity.max_abs_error < request.parity.atol for parity in report.extra_parity)

    session = ort.InferenceSession(artifact.model_bytes, providers=["CPUExecutionProvider"])
    generator = np.random.default_rng(11)
    for batch_size in (1, 6):
        arrays = [generator.normal(size=(batch_size, spec.shape[1])).astype(np.float32) for spec in inputs]
        actual = session.run([spec.name for spec in outputs], {spec.name: a for spec, a in zip(inputs, arrays)})
        with torch.inference_mode():
            expected = [value.numpy() for value in policy.export_forward(*(torch.from_numpy(a) for a in arrays))]
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("violating_forward", "error"),
    [
        # A static width that contradicts the declaration is caught by validation.
        (
            lambda net, obs: (torch.cat([net(obs), net(obs)], dim=-1),),
            (ValueError, "'actions' must be float32 \\(None, 2\\), got float32 \\(None, 4\\)"),
        ),
        # Fewer outputs than names cannot even be exported.
        (
            lambda net, obs: (),
            (RuntimeError, "number of output names"),
        ),
    ],
)
def test_pipeline_rejects_a_forward_that_breaks_its_declared_contract(tmp_path, violating_forward, error) -> None:
    class Wrong(_FeedForward):
        def export_forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return violating_forward(self.net, obs)

    with pytest.raises(error[0], match=error[1]):
        export_step_policy(Wrong(), _request(tmp_path), source="test/step")


def test_pipeline_rejects_a_policy_that_is_not_a_torch_module(tmp_path: Path) -> None:
    class NotAModule:
        export_inputs = _FeedForward.export_inputs
        export_outputs = _FeedForward.export_outputs
        export_forward = _FeedForward.export_forward

    with pytest.raises(TypeError, match="requires a torch.nn.Module"):
        export_step_policy(NotAModule(), _request(tmp_path), source="test/step")
