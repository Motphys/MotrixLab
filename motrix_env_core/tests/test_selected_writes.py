# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Selected writes compile immutably to ordered exact backend targets."""

from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import pytest
from model_fakes import identity_entity_names

from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import SimModel
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import (
    AddBodyLinearVelocityWrite,
    BodyAngularVelocityWrite,
    BodyLinearVelocityWrite,
    BodyPositionWrite,
    BodyRotationWrite,
    BodyWrite,
    JointPositionWrite,
    JointVelocityWrite,
    JointWrite,
    SimWriteCompiler,
    WriteProgram,
)


@pytest.fixture
def model() -> SimModel:

    return SimModel(
        entity_map=SceneEntityMap(
            entities={
                "robot": identity_entity_names(
                    joints=("left_hip", "right_hip", "left_knee", "right_knee"), links=("robot/root",)
                )
            },
            root_links={"robot": "robot/root"},
            actuator_names=(),
        ),
        query_values={},
    )


JOINT_WRITES = [
    (JointPositionWrite, "compile_joint_position"),
    (JointVelocityWrite, "compile_joint_velocity"),
]
BODY_WRITES = [
    (BodyPositionWrite, "compile_body_position"),
    (BodyRotationWrite, "compile_body_rotation"),
    (BodyLinearVelocityWrite, "compile_body_linear_velocity"),
    (BodyAngularVelocityWrite, "compile_body_angular_velocity"),
    (AddBodyLinearVelocityWrite, "compile_add_body_linear_velocity"),
]


@pytest.mark.parametrize("kind,hook", JOINT_WRITES)
@pytest.mark.parametrize(
    "selection,targets",
    [
        (JointSelector(names=("right_knee", "left_hip")), ("right_knee", "left_hip")),
        (JointSelector(patterns=(".*_knee", ".*_hip")), ("left_hip", "right_hip", "left_knee", "right_knee")),
        (
            JointSelector(patterns=(".*_knee", ".*_hip"), preserve_order=True),
            ("left_knee", "right_knee", "left_hip", "right_hip"),
        ),
    ],
)
def test_joint_writes_compile_ordered_exact_targets(
    model: SimModel, kind: type[JointWrite], hook: str, selection: JointSelector, targets: tuple[str, ...]
) -> None:
    write = kind(selection=selection)
    original_hash = hash(write)
    lookup = {write: "original"}
    assert hash(write) == original_hash
    assert lookup[write] == "original"
    with pytest.raises(FrozenInstanceError):
        write.selection = JointSelector(entity=None, names=targets)
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = model.entity_map
    write.compile_with(compiler, "joints")
    getattr(compiler, hook).assert_called_once_with("joints", targets)


@pytest.mark.parametrize("kind,hook", BODY_WRITES)
def test_body_writes_compile_root_to_singleton_exact_targets(model: SimModel, kind: type[BodyWrite], hook: str) -> None:
    selection = BodySelector()
    write = kind(selection=selection)
    original_hash = hash(write)
    lookup = {write: "original"}
    assert hash(write) == original_hash
    assert lookup[write] == "original"
    with pytest.raises(FrozenInstanceError):
        write.selection = BodySelector(entity=None, names=("other",))
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = model.entity_map
    write.compile_with(compiler, "base")
    getattr(compiler, hook).assert_called_once_with("base", "robot/root")


@pytest.mark.parametrize("kind,hook", JOINT_WRITES + BODY_WRITES)
def test_write_target_modes_and_dispatch_errors(model: SimModel, kind: type[JointWrite | BodyWrite], hook: str) -> None:
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = model.entity_map
    selection = (
        JointSelector(entity=None, names=("second", "first"))
        if issubclass(kind, JointWrite)
        else BodySelector(entity=None, names=("second", "first"))
    )
    exact = kind(selection=selection)
    exact.compile_with(compiler, "target")
    getattr(compiler, hook).assert_called_once_with("target", ("second", "first"))
    compiler.reset_mock()
    missing = JointSelector("missing") if issubclass(kind, JointWrite) else BodySelector("missing")
    with pytest.raises(ValueError, match="target.*unknown entity.*missing"):
        kind(selection=missing).compile_with(compiler, "target")
    getattr(compiler, hook).assert_not_called()


@pytest.mark.parametrize("kind,hook", JOINT_WRITES)
@pytest.mark.parametrize(
    "selection,message",
    [
        (JointSelector(names=("absent",)), "unknown name"),
        (JointSelector(names=("left_hip", "left_hip")), "duplicate name"),
        (JointSelector(patterns=("absent",)), "matches no names"),
        (JointSelector(patterns=("[",)), "invalid regex"),
        (JointSelector(patterns=(".*_hip", "left_hip")), "overlaps"),
    ],
)
def test_joint_write_compilation_preserves_contextual_selection_errors(
    model: SimModel, kind: type[JointWrite], hook: str, selection: JointSelector, message: str
) -> None:
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = model.entity_map
    with pytest.raises(ValueError, match=f"joints.*{message}"):
        kind(selection=selection).compile_with(compiler, "joints")
    getattr(compiler, hook).assert_not_called()


def test_backend_passes_original_write_declarations(model: SimModel) -> None:
    backend = Mock(spec=SimBackend)
    backend.entity_map = model.entity_map
    backend._compile_writes = Mock()
    program = Mock(spec=WriteProgram)
    backend._compile_writes.return_value = program
    root = BodySelector()
    joints = JointSelector(names=("right_knee", "left_hip"))
    writes = {
        "position": joints.write.position,
        "velocity": JointSelector(names=("left_knee",)).write.velocity,
        "base": root.write.position,
        "rotation": root.write.quaternion,
        "linear": root.write.linear_velocity,
        "angular": root.write.angular_velocity,
    }
    assert writes["position"] == JointPositionWrite(selection=joints)
    assert writes["position"].selection is joints
    assert writes["base"].selection is root
    result = SimBackend.compile_writes(backend, writes, forward_kinematics=False)
    assert result is program
    backend._compile_writes.assert_called_once_with(
        writes,
        reset=False,
        reset_overrides=True,
        forward_kinematics=False,
    )
    assert all(write.selection is not None for write in writes.values())


@pytest.mark.parametrize("kind,hook", JOINT_WRITES)
def test_entity_joint_writes_select_all_joints_in_entity_order(
    model: SimModel, kind: type[JointWrite], hook: str
) -> None:
    selection = JointSelector("robot")
    write = kind(selection=selection)
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = model.entity_map
    write.compile_with(compiler, "joints")
    getattr(compiler, hook).assert_called_once_with("joints", ("left_hip", "right_hip", "left_knee", "right_knee"))
