# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""ONNX policy runtime tests."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from motrix_deploy.artifact import Artifact, DeploymentManifest
from motrix_deploy.contracts import TensorSpec
from motrix_deploy.errors import ValidationError
from motrix_deploy.policy import NoOpPolicy, OnnxPolicy, Policy
from motrix_deploy.policy.torch_adapter import load_onnx_inference


def test_decision_runtime_only_requires_infer() -> None:
    class Planner(Policy):
        def infer(self, observation):
            return observation[::-1].copy()

    runtime = Planner()
    runtime.reset()
    np.testing.assert_array_equal(runtime.infer(np.array([1, 2], dtype=np.float32)), [2, 1])


def test_noop_returns_independent_zero_actions_and_ignores_observation() -> None:
    runtime = NoOpPolicy(3)
    first = runtime.infer(np.array([1.0], dtype=np.float32))
    assert first.shape == (3,) and first.dtype == np.float32
    np.testing.assert_array_equal(first, np.zeros(3))
    first[:] = 10
    runtime.reset()
    np.testing.assert_array_equal(runtime.infer(np.arange(10, dtype=np.float32)), np.zeros(3))


def _write_linear_model(
    path: Path,
    *,
    output_name: str = "action",
    nan_output: bool = False,
    dynamic_batch: bool = False,
) -> None:
    weight = numpy_helper.from_array(
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]], dtype=np.float32),
        name="weight",
    )
    nodes = [helper.make_node("MatMul", ["observation", "weight"], ["linear" if nan_output else output_name])]
    initializers = [weight]
    if nan_output:
        initializers.append(numpy_helper.from_array(np.full((1, 2), np.nan, dtype=np.float32), name="bias"))
        nodes.append(helper.make_node("Add", ["linear", "bias"], [output_name]))
    graph = helper.make_graph(
        nodes,
        "fixture_policy",
        [helper.make_tensor_value_info("observation", TensorProto.FLOAT, ["batch_size" if dynamic_batch else 1, 4])],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, ["batch_size" if dynamic_batch else 1, 2])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, path)


@pytest.mark.integration
def test_onnx_inference_preserves_one_torch_row(
    tmp_path: Path, manifest_factory: Callable[[], DeploymentManifest]
) -> None:
    artifact = Artifact(tmp_path, manifest_factory())
    artifact.policy_path.parent.mkdir()
    _write_linear_model(artifact.policy_path)
    infer = load_onnx_inference(artifact)
    obs = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    torch.testing.assert_close(infer(obs), torch.tensor([[4.0, 5.0]]))
    with pytest.raises(ValidationError, match="policy.input"):
        infer(obs.expand(2, -1))


@pytest.mark.integration
def test_onnx_policy_validates_io_and_runs_float32(tmp_path: Path) -> None:
    path = tmp_path / "policy.onnx"
    _write_linear_model(path)
    runtime = OnnxPolicy(
        path,
        TensorSpec(name="observation", shape=(1, 4)),
        TensorSpec(name="action", shape=(1, 2)),
    )

    output = runtime.infer(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    np.testing.assert_array_equal(output, [4.0, 5.0])
    assert output.dtype == np.float32


@pytest.mark.integration
def test_onnx_policy_accepts_dynamic_model_batch_for_single_sample_runtime(tmp_path: Path) -> None:
    path = tmp_path / "policy.onnx"
    _write_linear_model(path, dynamic_batch=True)
    runtime = OnnxPolicy(
        path,
        TensorSpec(name="observation", shape=(1, 4)),
        TensorSpec(name="action", shape=(1, 2)),
    )

    output = runtime.infer(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    np.testing.assert_array_equal(output, [4.0, 5.0])


@pytest.mark.integration
def test_onnx_policy_rejects_manifest_name_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "policy.onnx"
    _write_linear_model(path, output_name="actual_action")

    with pytest.raises(ValidationError, match="policy.output.name"):
        OnnxPolicy(
            path,
            TensorSpec(name="observation", shape=(1, 4)),
            TensorSpec(name="action", shape=(1, 2)),
        )


@pytest.mark.integration
def test_onnx_policy_rejects_non_finite_input(tmp_path: Path) -> None:
    path = tmp_path / "policy.onnx"
    _write_linear_model(path)
    runtime = OnnxPolicy(
        path,
        TensorSpec(name="observation", shape=(1, 4)),
        TensorSpec(name="action", shape=(1, 2)),
    )

    with pytest.raises(ValidationError, match="finite values"):
        runtime.infer(np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32))


@pytest.mark.integration
def test_onnx_policy_rejects_non_finite_output(tmp_path: Path) -> None:
    path = tmp_path / "policy.onnx"
    _write_linear_model(path, nan_output=True)
    runtime = OnnxPolicy(
        path,
        TensorSpec(name="observation", shape=(1, 4)),
        TensorSpec(name="action", shape=(1, 2)),
    )

    with pytest.raises(ValidationError, match="finite values"):
        runtime.infer(np.zeros(4, dtype=np.float32))
