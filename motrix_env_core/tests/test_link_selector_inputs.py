# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Link declarations compile exact backend targets without leaking model objects."""

from collections.abc import Mapping
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
from model_fakes import identity_entity_names

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import (
    InitialBasePositionQuery,
    InitialBaseQuaternionQuery,
    InitialBodyJointPositionQuery,
    SimModel,
    SimModelCompiler,
)
from motrix_env_core.sim.read import (
    BodyJointPositionQuery,
    BodyJointVelocityQuery,
    LinkAngularVelocityQuery,
    LinkLinearVelocityQuery,
    LinkPositionQuery,
    LinkQuaternionQuery,
    ReadProgram,
    SimDataQuery,
    SimDataQueryCompiler,
)
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector
from motrix_env_core.sim.write import AddBodyLinearVelocityWrite, BodyPositionWrite, SimWriteCompiler, WriteProgram


@pytest.fixture
def model() -> SimModel:

    return SimModel(
        entity_map=SceneEntityMap(
            entities={"robot": identity_entity_names(joints=("hip", "ball"), links=("robot/root", "left", "right"))},
            root_links={"robot": "robot/root"},
            actuator_names=("outside", "drive"),
        ),
        query_values={},
    )


@pytest.mark.parametrize(
    "signal,kind,hook",
    [
        ("position", LinkPositionQuery, "compile_links_position"),
        ("quaternion", LinkQuaternionQuery, "compile_links_quaternion"),
        ("linear_velocity", LinkLinearVelocityQuery, "compile_links_linear_velocity"),
        ("angular_velocity", LinkAngularVelocityQuery, "compile_links_angular_velocity"),
    ],
)
def test_link_signals_compile_immutably_to_exact_targets(
    model: SimModel, signal: str, kind: type[SimDataQuery], hook: str
) -> None:
    base = RootLinkSelector("robot")
    links = LinkSelector(patterns=("right", "left"), preserve_order=True)
    for selector, exact in [
        (base, "robot/root"),
        (LinkSelector(entity=None, names="file_only/root"), "file_only/root"),
        (links, ("right", "left")),
        (LinkSelector(names=("robot/root",)), ("robot/root",)),
    ]:
        query = getattr(selector, signal)
        compiler = Mock(spec=SimDataQueryCompiler)
        compiler.entity_map = model.entity_map
        query.compile_with(compiler, key="links")
        getattr(compiler, hook).assert_called_once_with("links", exact)


@pytest.mark.parametrize(
    "kind,hook",
    [(BodyJointPositionQuery, "compile_body_joint_position"), (BodyJointVelocityQuery, "compile_body_joint_velocity")],
)
def test_body_joint_selection_preserves_articulated_dof_dispatch(
    model: SimModel, kind: type[SimDataQuery], hook: str
) -> None:
    selector = BodySelector()
    query = kind(selection=selector)
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = model.entity_map
    query.compile_with(compiler, key="joints")
    getattr(compiler, hook).assert_called_once_with("joints", "robot/root")
    with pytest.raises(ValueError, match="joints.*unknown entity.*missing"):
        kind(selection=BodySelector("missing")).compile_with(compiler, key="joints")


class _Backend(SimBackend):
    def __init__(self, model: SimModel) -> None:
        super().__init__(SceneCfg(), SimCfg(), 1)
        self._entity_map = model.entity_map
        self._model_compiler = Mock(spec=SimModelCompiler)
        self._model_compiler.compile.return_value = model
        self._write_compiler = Mock(spec=SimWriteCompiler)
        self._write_compiler.compile.return_value = Mock(spec=WriteProgram)
        self.native_reads = Mock(return_value=Mock(spec=ReadProgram))

    @property
    def entity_map(self) -> SceneEntityMap:
        return self._entity_map

    @property
    def num_dof_pos(self) -> int:
        return 0

    @property
    def num_dof_vel(self) -> int:
        return 0

    @property
    def num_actuators(self) -> int:
        return 0

    def _compile_model(self, queries) -> SimModel:
        return self._model_compiler.compile(self._scene, queries)

    def _compile_writes(self, writes, *, reset: bool, forward_kinematics: bool) -> WriteProgram:
        return self._write_compiler.compile(writes, reset=reset, forward_kinematics=forward_kinematics)

    def _compile_reads(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        return self.native_reads(queries)

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        raise NotImplementedError


def test_backend_passes_selected_reads_and_writes_without_model_compilation(model: SimModel) -> None:
    backend = _Backend(model)
    selected = RootLinkSelector("robot")
    backend.compile_reads({"base": selected.position})
    resolved = backend.native_reads.call_args.args[0]["base"]
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = backend.entity_map
    resolved.compile_with(compiler, key="base")
    compiler.compile_links_position.assert_called_once_with("base", "robot/root")
    result = backend.compile_writes({"kick": AddBodyLinearVelocityWrite(selection=BodySelector())})
    assert result is backend._write_compiler.compile.return_value
    assert backend._write_compiler.compile.call_args.args[0] == {
        "kick": AddBodyLinearVelocityWrite(selection=BodySelector())
    }
    backend._model_compiler.compile.assert_not_called()


def test_model_compilation_does_not_change_runtime_map_resolution(model: SimModel) -> None:
    backend = _Backend(model)
    backend._model_compiler.compile.return_value = replace(model, entity_map=SceneEntityMap())
    backend.compile_model(())
    backend._model_compiler.compile.side_effect = ValueError("invalid model query")
    with pytest.raises(ValueError, match="invalid model query"):
        backend.compile_model(())
    backend.compile_reads({"base": RootLinkSelector("robot").position})
    resolved = backend.native_reads.call_args.args[0]["base"]
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = backend.entity_map
    resolved.compile_with(compiler, key="base")
    compiler.compile_links_position.assert_called_once_with("base", "robot/root")
    assert backend.entity_map is model.entity_map


def test_exact_declarations_preserve_identity_at_native_compilation(model: SimModel) -> None:
    backend = _Backend(model)
    query = LinkPositionQuery(selection=LinkSelector(entity=None, names="robot/root"))
    write = BodyPositionWrite(selection=BodySelector(entity=None, names=("robot/root",)))
    backend.compile_reads({"base": query})
    backend.compile_writes({"position": write})
    assert backend.native_reads.call_args.args[0]["base"] is query
    assert backend._write_compiler.compile.call_args.args[0]["position"] is write


def test_selected_write_dispatch_compiles_root_target(model: SimModel) -> None:
    write = AddBodyLinearVelocityWrite(selection=BodySelector())
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = model.entity_map
    write.compile_with(compiler, "kick")
    compiler.compile_add_body_linear_velocity.assert_called_once_with("kick", "robot/root")


def test_initial_body_joint_positions_preserve_multi_dof_coordinate_axis(model: SimModel) -> None:
    query = InitialBodyJointPositionQuery()
    values = torch.zeros(5)
    model = replace(model, query_values={query: values})
    assert values.numel() > len(model.entity_map.entities["robot"].joints)
    assert query.resolve(model, context="joint reference") is values


def test_body_inputs_borrow_initial_tensors(model: SimModel) -> None:
    root = BodySelector()
    position = torch.tensor([1.0, 2.0, 3.0])
    quaternion = torch.tensor([0.0, 0.0, 0.0, 1.0])
    model = replace(model, query_values={root.default_position: position, root.default_quaternion: quaternion})
    assert root.root == RootLinkSelector("robot")
    assert root.default_position.resolve(model, context="position") is position
    assert root.default_quaternion.resolve(model, context="quaternion") is quaternion


@pytest.mark.parametrize(
    "kind,hook",
    [(BodyJointPositionQuery, "compile_body_joint_position"), (BodyJointVelocityQuery, "compile_body_joint_velocity")],
)
def test_body_joint_queries_preserve_layout_across_scenes(kind: type[SimDataQuery], hook: str) -> None:
    query = kind(selection=BodySelector())
    for body in ("first/base", "second/base", "first/base"):
        compiler = Mock(spec=SimDataQueryCompiler)
        compiler.entity_map = SceneEntityMap(root_links={"robot": body})
        query.compile_with(compiler, key="joints")
        getattr(compiler, hook).assert_called_once_with("joints", body)
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap()
    kind(selection=BodySelector(entity=None, names=("literal[0]",))).compile_with(compiler, key="exact")
    getattr(compiler, hook).assert_called_once_with("exact", ("literal[0]",))
    compiler.reset_mock()
    kind(selection=BodySelector(entity=None, names=("second", "first"))).compile_with(compiler, key="joints")
    getattr(compiler, hook).assert_called_once_with("joints", ("second", "first"))


@pytest.mark.parametrize(
    "kind,hook",
    [
        (InitialBasePositionQuery, "compile_initial_base_position"),
        (InitialBaseQuaternionQuery, "compile_initial_base_quaternion"),
        (InitialBodyJointPositionQuery, "compile_initial_body_joint_position"),
    ],
)
def test_initial_body_queries_preserve_scalar_and_collection_targets(
    kind: type[InitialBasePositionQuery | InitialBaseQuaternionQuery | InitialBodyJointPositionQuery], hook: str
) -> None:
    query = kind(selection=BodySelector())
    for body in ("first/base", "second/base", "first/base"):
        compiler = Mock(spec=SimModelCompiler)
        compiler.entity_map = SceneEntityMap(root_links={"robot": body})
        query.compile_with(compiler)
        getattr(compiler, hook).assert_called_once_with(body)
    compiler = Mock(spec=SimModelCompiler)
    compiler.entity_map = SceneEntityMap()
    kind(selection=BodySelector(entity=None, names=("literal[0]",))).compile_with(compiler)
    getattr(compiler, hook).assert_called_once_with(("literal[0]",))
    compiler.reset_mock()
    kind(selection=BodySelector(entity=None, names=("second", "first"))).compile_with(compiler)
    getattr(compiler, hook).assert_called_once_with(("second", "first"))
