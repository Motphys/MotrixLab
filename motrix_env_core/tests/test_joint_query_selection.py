# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Joint declarations compile ordered targets without scene-specific state."""

from unittest.mock import Mock

import pytest

from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.read import (
    JointPositionQuery,
    JointQuery,
    JointVelocityQuery,
    ReadProgram,
    SimDataQueryCompiler,
)
from motrix_env_core.sim.selection.joint import JointSelector


@pytest.mark.parametrize(
    "kind,hook", [(JointPositionQuery, "compile_joints_position"), (JointVelocityQuery, "compile_joints_velocity")]
)
def test_selection_compiles_without_mutation_across_scenes(kind: type[JointQuery], hook: str) -> None:
    selection = JointSelector(patterns=("ankle", "hip"), preserve_order=True)
    declaration = kind(selection=selection)
    original_hash = hash(declaration)
    lookup = {declaration: "original"}
    for prefix in ("first/", "second/"):
        compiler = Mock(spec=SimDataQueryCompiler)
        compiler.entity_map = SceneEntityMap(
            entities={"robot": EntityNames(joints={name: prefix + name for name in ("hip", "knee", "ankle")})}
        )
        declaration.compile_with(compiler, key="joints")
        getattr(compiler, hook).assert_called_once_with("joints", (prefix + "ankle", prefix + "hip"))
    assert hash(declaration) == original_hash
    assert lookup[declaration] == "original"


def test_selector_signal_properties_create_equivalent_lazy_declarations() -> None:
    selection = JointSelector(patterns=("ankle", "hip"), preserve_order=True)
    assert selection.position == JointPositionQuery(selection=selection)
    assert selection.velocity == JointVelocityQuery(selection=selection)
    assert selection.position.selection is selection.velocity.selection is selection
    assert selection.position is not selection.position
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap()
    missing = JointSelector(entity="missing")
    assert missing.position.selection is missing
    with pytest.raises(ValueError, match="joints.*unknown entity"):
        missing.position.compile_with(compiler, key="joints")
    compiler.compile_joints_position.assert_not_called()


def test_backend_passes_original_declarations_without_model_compilation() -> None:
    backend = Mock(spec=SimBackend)
    backend._compile_reads.return_value = Mock(spec=ReadProgram)
    declaration = JointPositionQuery(selection=JointSelector())
    concrete = JointVelocityQuery(selection=JointSelector(entity=None, names=("ankle", "hip")))
    queries = {"selected": declaration, "concrete": concrete}
    program = SimBackend.compile_reads(backend, queries)
    assert program is backend._compile_reads.return_value
    actual = backend._compile_reads.call_args.args[0]
    assert actual["selected"] is declaration
    assert actual["concrete"] is concrete
    backend.compile_model.assert_not_called()


def test_exact_local_names_validate_at_compiler_dispatch() -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap(entities={"robot": EntityNames(joints={"hip": "r_hip"})})
    query = JointPositionQuery(selection=JointSelector(names=("outside",)))
    with pytest.raises(ValueError, match="position.*unknown name 'outside'"):
        query.compile_with(compiler, key="position")
    compiler.compile_joints_position.assert_not_called()
