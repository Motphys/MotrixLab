# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Joint declarations compile ordered targets without scene-specific state."""

from unittest.mock import Mock, patch

import pytest

from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.read import (
    JointPositionQuery,
    JointQuery,
    JointVelocityQuery,
    ReadProgram,
    ReadRef,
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
        declaration.compile_with(compiler)
        getattr(compiler, hook).assert_called_once_with((prefix + "ankle", prefix + "hip"))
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
    with pytest.raises(ValueError, match="Simulator query.*unknown entity"):
        missing.position.compile_with(compiler)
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
    with pytest.raises(ValueError, match="Simulator query.*unknown name 'outside'"):
        query.compile_with(compiler)
    compiler.compile_joints_position.assert_not_called()


def test_concrete_query_dispatch_returns_anonymous_reference_without_resolving() -> None:
    query = JointPositionQuery(selection=JointSelector(entity="missing"))
    compiler = Mock(spec=SimDataQueryCompiler)
    ref = ReadRef(0)
    compiler.compile_joints_position.return_value = ref
    with patch.object(JointSelector, "resolve", side_effect=AssertionError("targets are already resolved")):
        assert query.compile_targets(compiler, ("engine/hip",)) is ref
    compiler.compile_joints_position.assert_called_once_with(("engine/hip",))


def test_named_compilation_binds_equal_aliases_and_resolves_again_for_next_scene() -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    ref = ReadRef(0)
    compiler.compile_joints_position.return_value = ref
    original = JointSelector(names=("hip",)).position
    alias = JointSelector(names=("hip",)).position
    declarations = {"observation": original, "reward": alias}
    assert alias == original and alias is not original
    resolve = JointSelector.resolve
    with patch.object(JointSelector, "resolve", autospec=True, side_effect=resolve) as routed:
        for prefix in ("first/", "second/"):
            compiler.entity_map = SceneEntityMap(entities={"robot": EntityNames(joints={"hip": prefix + "hip"})})
            result = SimDataQueryCompiler.compile(compiler, declarations)
            assert result is compiler._build_program.return_value
            compiler.compile_joints_position.assert_called_once_with((prefix + "hip",))
            actual, bindings = compiler._build_program.call_args.args
            assert actual["observation"] is original
            assert actual["reward"] is alias
            assert bindings == {"observation": ref, "reward": ref}
            assert bindings["observation"] is bindings["reward"]
            compiler.compile_joints_position.reset_mock()
        assert routed.call_count == 2


@pytest.mark.parametrize("backend_error", [False, True], ids=["selection", "backend"])
def test_named_compilation_adds_logical_key_to_failure(backend_error: bool) -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap(entities={"robot": EntityNames(joints={"hip": "engine/hip"})})
    query = JointSelector(names=("hip" if backend_error else "missing",)).position
    if backend_error:
        compiler.compile_joints_position.side_effect = NotImplementedError("unsupported read")
    error_type = NotImplementedError if backend_error else ValueError
    detail = "unsupported read" if backend_error else "unknown name"
    with pytest.raises(error_type, match=f"reward.energy.*{detail}"):
        SimDataQueryCompiler.compile(compiler, {"reward.energy": query})
    compiler._build_program.assert_not_called()
