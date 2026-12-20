# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from dataclasses import FrozenInstanceError, dataclass

import numpy as np
import pytest
import torch

from motrix_env_core.manager.kernel_data import (
    is_kernel_data,
    iter_leaves,
    leaf_value_type,
    validate_kernel_data,
)


@dataclass(frozen=True, slots=True)
class _Pose:
    position: torch.Tensor
    orientation: torch.Tensor


@dataclass(frozen=True, slots=True)
class _RobotBase:
    velocity: torch.Tensor


@dataclass(frozen=True, slots=True)
class _Robot(_RobotBase):
    pose: _Pose


@dataclass(frozen=True, slots=True)
class _Tracking:
    robot: _Robot
    phase: float


@dataclass(frozen=True, slots=True)
class _Cyclic:
    child: "_Cyclic"


def test_kernel_data_is_frozen_and_compiles_nested_inherited_leaves() -> None:
    value = _Tracking(
        _Robot(torch.asarray([[1.0, 2.0]], dtype=torch.float32), _Pose(torch.asarray([[3.0]]), torch.asarray([4.0]))),
        0.5,
    )
    with pytest.raises(FrozenInstanceError):
        value.phase = 1.0  # type: ignore[misc]

    leaves = [(path, leaf_value) for path, _, leaf_value in iter_leaves(value)]
    assert [path for path, _ in leaves] == [
        ("robot", "velocity"),
        ("robot", "pose", "position"),
        ("robot", "pose", "orientation"),
        ("phase",),
    ]
    annotations = [annotation for _, annotation, _ in iter_leaves(value)]
    assert leaf_value_type(annotations[0]) is torch.Tensor
    assert leaf_value_type(annotations[-1]) is float


def test_kernel_data_accepts_tensor_leaves() -> None:
    @dataclass(frozen=True, slots=True)
    class _Tensors:
        buffer: torch.Tensor

    buffer = torch.zeros((2, 3), dtype=torch.float32)
    value = _Tensors(buffer)
    leaves = list(iter_leaves(value))
    assert [leaf_value for _, _, leaf_value in leaves] == [buffer]
    assert leaf_value_type(leaves[0][1]) is torch.Tensor


def test_kernel_data_accepts_numeric_tuple_leaves() -> None:
    @dataclass(frozen=True, slots=True)
    class _Ranges:
        scale: tuple[float, float]
        noise: tuple[float, float, float]

    value = _Ranges((0.8, 1.2), (0.0, 0.01, 0.0))
    assert validate_kernel_data(value, context="ranges") is value
    leaves = list(iter_leaves(value))
    assert [leaf_value_type(annotation) for _, annotation, _ in leaves] == [tuple, tuple]
    assert [leaf_value for _, _, leaf_value in leaves] == [(0.8, 1.2), (0.0, 0.01, 0.0)]


def test_kernel_data_rejects_ndarray_leaves() -> None:
    @dataclass(frozen=True, slots=True)
    class _Numpy:
        position: np.ndarray

    with pytest.raises(TypeError, match="expected a tensor, a numeric scalar, or a numeric tuple"):
        validate_kernel_data(_Numpy(np.zeros(2)), context="numpy")


def test_iter_leaves_rejects_wrong_class_field() -> None:
    @dataclass(frozen=True, slots=True)
    class _Inner:
        x: torch.Tensor

    @dataclass(frozen=True, slots=True)
    class _Outer:
        inner: _Inner

    @dataclass(frozen=True, slots=True)
    class _Impostor:
        x: torch.Tensor

    with pytest.raises(TypeError, match="must be _Inner, got _Impostor"):
        list(iter_leaves(_Outer(_Impostor(torch.zeros(1)))))  # type: ignore[arg-type]


def test_iter_leaves_rejects_class_cycle() -> None:
    @dataclass(frozen=True, slots=True)
    class _Node:
        child: _Cyclic

    with pytest.raises(TypeError, match="cycle detected"):
        list(iter_leaves(_Node(_Cyclic(None))))  # type: ignore[arg-type]


def test_iter_leaves_walks_nested_mappings_and_dataclasses_without_copying_tensors() -> None:
    @dataclass(frozen=True, slots=True)
    class _MappedState:
        poses: Mapping[str, _Pose]
        values: Mapping[str, Mapping[str, torch.Tensor]]

    position = torch.zeros(2, 3)
    orientation = torch.ones(2, 4)
    value = _MappedState({"robot": _Pose(position, orientation)}, {"sensor": {"position": position}})

    assert validate_kernel_data(value, context="mapped state") is value
    leaves = list(iter_leaves(value))
    assert [path for path, _, _ in leaves] == [
        ("poses", "robot", "position"),
        ("poses", "robot", "orientation"),
        ("values", "sensor", "position"),
    ]
    assert leaves[0][2] is leaves[2][2] is position
    assert leaves[1][2] is orientation


def test_iter_leaves_rejects_mapping_annotation_without_mapping_value() -> None:
    @dataclass(frozen=True, slots=True)
    class _HoldsMapping:
        values: Mapping[str, float]

    with pytest.raises(TypeError, match="requires a Mapping value"):
        list(iter_leaves(_HoldsMapping([1.0])))  # type: ignore[arg-type]


def test_kernel_data_validates_sim_named_fields_as_ordinary_mappings() -> None:
    @dataclass(frozen=True, slots=True)
    class _SimState:
        sim: dict[str, torch.Tensor]
        sim_status: str

    tensor = torch.ones(2, 3)
    value = _SimState({"position": tensor}, "invalid")
    leaves = list(iter_leaves(value))
    assert [path for path, _, _ in leaves] == [("sim", "position"), ("sim_status",)]
    assert leaves[0][2] is tensor
    with pytest.raises(TypeError, match="sim_status expected a tensor"):
        validate_kernel_data(value, context="sim state")


def test_kernel_data_rejects_unsupported_leaf() -> None:
    @dataclass(frozen=True, slots=True)
    class _Invalid:
        label: str

    with pytest.raises(TypeError, match="expected a tensor"):
        validate_kernel_data(_Invalid("invalid"), context="invalid")


def test_ndarrays_and_tensors_are_not_kernel_data_values() -> None:
    assert not is_kernel_data(np.zeros(2))
    assert not is_kernel_data(torch.zeros(2))
    assert is_kernel_data(_Pose(torch.zeros(2), torch.zeros(2)))


def test_kernel_data_base_class_field_accepts_subclass_instance() -> None:
    """A field annotated with a kernel-data base walks the runtime type's leaves."""

    @dataclass(frozen=True, slots=True)
    class _CurriculumBase:
        pass

    @dataclass(frozen=True, slots=True)
    class _Uniform(_CurriculumBase):
        num_frames: int

    @dataclass(frozen=True, slots=True)
    class _Adaptive(_CurriculumBase):
        failed: torch.Tensor
        cdf: torch.Tensor

    @dataclass(frozen=True, slots=True)
    class _Impostor:
        failed: torch.Tensor

    @dataclass(frozen=True, slots=True)
    class _Command:
        sampler: _CurriculumBase

    adaptive = _Command(_Adaptive(torch.zeros(3), torch.ones(3)))
    leaves = [(path, leaf_value) for path, _, leaf_value in iter_leaves(adaptive)]
    assert [path for path, _ in leaves] == [("sampler", "failed"), ("sampler", "cdf")]
    assert leaves[0][1] is adaptive.sampler.failed
    validate_kernel_data(adaptive, context="adaptive command")

    uniform = _Command(_Uniform(128))
    assert [(path, leaf_value) for path, _, leaf_value in iter_leaves(uniform)] == [(("sampler", "num_frames"), 128)]

    with pytest.raises(TypeError, match="must be _CurriculumBase, got _Impostor"):
        list(iter_leaves(_Command(_Impostor(torch.zeros(1)))))  # type: ignore[arg-type]


def test_kernel_data_validation_compiles_with_forward_annotations() -> None:
    @dataclass(frozen=True, slots=True)
    class _ForwardState:
        pose: "_Pose"
        scale: "float"

    def evaluate(tensor: torch.Tensor) -> torch.Tensor:
        state = _ForwardState(_Pose(tensor, tensor), 0.5)
        validate_kernel_data(state, context="compiled state")
        return state.pose.position * state.scale

    compiled = torch.compile(evaluate, backend="aot_eager", fullgraph=True, dynamic=False)
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    torch.testing.assert_close(compiled(tensor), tensor * 0.5)
    torch.testing.assert_close(compiled(tensor + 1), (tensor + 1) * 0.5)


def test_manager_context_construction_compiles_and_preserves_live_tensors() -> None:
    from motrix_env_core.manager.context import ManagerContext
    from motrix_env_core.manager.random import RandomSource

    rand = RandomSource()

    def evaluate(tensor: torch.Tensor) -> torch.Tensor:
        ctx = ManagerContext(
            env_id=torch.arange(tensor.shape[0]),
            actions={},
            commands={},
            metrics={"value": tensor},
            dt=0.02,
            sim_reset_requested=torch.zeros(tensor.shape[0], dtype=torch.bool),
            terminated=torch.zeros(tensor.shape[0], dtype=torch.bool),
            truncated=torch.zeros(tensor.shape[0], dtype=torch.bool),
            sim_failed=torch.zeros(tensor.shape[0], dtype=torch.bool),
            episode_steps=torch.zeros(tensor.shape[0], dtype=torch.int64),
            common_steps=torch.zeros((), dtype=torch.int64),
            max_episode_steps=0,
            rand=rand,
            reward=tensor,
        )
        ctx.metrics["value"].add_(ctx.dt)
        return ctx.reward

    compiled = torch.compile(evaluate, backend="aot_eager", fullgraph=True, dynamic=False)
    for initial in (0.0, 1.0):
        tensor = torch.full((2,), initial)
        actual = compiled(tensor)
        torch.testing.assert_close(actual, torch.full((2,), initial + 0.02))
        assert actual.data_ptr() == tensor.data_ptr()


@pytest.mark.parametrize("field,value", [("dt", "invalid"), ("reward", [0.0]), ("metrics", {"bad": "invalid"})])
def test_manager_context_rejects_invalid_leaves_at_construction(field: str, value) -> None:
    from motrix_env_core.manager.context import ManagerContext
    from motrix_env_core.manager.random import RandomSource

    fields = dict(
        env_id=torch.arange(2),
        actions={},
        commands={},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(2, dtype=torch.bool),
        terminated=torch.zeros(2, dtype=torch.bool),
        truncated=torch.zeros(2, dtype=torch.bool),
        sim_failed=torch.zeros(2, dtype=torch.bool),
        episode_steps=torch.zeros(2, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        rand=RandomSource(),
        reward=torch.zeros(2),
    )
    fields[field] = value
    with pytest.raises(TypeError, match="manager_context|KernelData"):
        ManagerContext(**fields)
