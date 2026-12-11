# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Kinematic writes share the body-selection and exact-target contracts."""

from unittest.mock import Mock

import pytest
from model_fakes import identity_entity_names

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import SimModel
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector
from motrix_env_core.sim.write import (
    KinematicBodyPositionWrite,
    KinematicBodyRotationWrite,
    SimWriteCompiler,
)


@pytest.fixture
def model() -> SimModel:

    return SimModel(
        entity_map=SceneEntityMap(
            entities={"marker": identity_entity_names(joints=(), links=("marker/root",))},
            root_links={"marker": "marker/root"},
            actuator_names=(),
        ),
        query_values={},
    )


@pytest.mark.parametrize(
    "kind,property_name,hook",
    [
        (KinematicBodyPositionWrite, "kinematic_position", "compile_kinematic_body_position"),
        (KinematicBodyRotationWrite, "kinematic_quaternion", "compile_kinematic_body_rotation"),
    ],
)
def test_kinematic_body_selection_compiles_immutably_and_dispatches(
    model: SimModel,
    kind: type[KinematicBodyPositionWrite | KinematicBodyRotationWrite],
    property_name: str,
    hook: str,
) -> None:
    selection = BodySelector("marker")
    write = getattr(selection.write, property_name)
    assert write == kind(selection=selection)
    assert write.selection is selection
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = model.entity_map
    write.compile_with(compiler, "marker")
    getattr(compiler, hook).assert_called_once_with("marker", "marker/root")


@pytest.mark.parametrize("kind", [KinematicBodyPositionWrite, KinematicBodyRotationWrite])
def test_kinematic_body_target_modes_and_contextual_errors(
    model: SimModel, kind: type[KinematicBodyPositionWrite | KinematicBodyRotationWrite]
) -> None:
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = model.entity_map
    with pytest.raises(ValueError, match="marker.*unknown entity.*missing"):
        kind(selection=BodySelector("missing")).compile_with(compiler, "marker")
    exact = kind(selection=BodySelector(entity=None, names=("second", "first")))
    exact.compile_with(compiler, "exact")
    hook = (
        "compile_kinematic_body_position" if kind is KinematicBodyPositionWrite else "compile_kinematic_body_rotation"
    )
    getattr(compiler, hook).assert_called_once_with("exact", ("second", "first"))


def test_body_resolution_preserves_local_singleton_and_literal_engine_order() -> None:
    entity_map = SceneEntityMap(root_links={"robot": "decorated/base"})
    local = BodySelector()
    assert local.resolve(entity_map) == "decorated/base"
    assert local.root == RootLinkSelector("robot")
    exact = BodySelector(entity=None, names=("second[0]", "first"))
    # Exact roots need neither entity ownership nor a scene-wide body inventory.
    assert exact.resolve(SceneEntityMap()) == ("second[0]", "first")
    assert exact.resolve(entity_map) == ("second[0]", "first")


@pytest.mark.parametrize("names", [None, (), ("same", "same")])
def test_engine_body_selection_requires_explicit_unique_roots(names: tuple[str, ...] | None) -> None:
    selection = BodySelector(entity=None, names=names)
    with pytest.raises(ValueError, match="body target"):
        selection.resolve(SceneEntityMap(), context="body target")
    with pytest.raises(ValueError, match="BodySelector.root"):
        _ = selection.root


def test_entity_body_selection_rejects_explicit_names() -> None:
    selection = BodySelector(names=("base",))
    with pytest.raises(ValueError, match="body target.*names require entity=None"):
        selection.resolve(SceneEntityMap(root_links={"robot": "base"}), context="body target")
    with pytest.raises(ValueError, match="BodySelector.root.*names require entity=None"):
        _ = selection.root


def test_engine_root_preserves_scalar_and_collection_layout() -> None:
    scalar = BodySelector(entity=None, names="literal[0]")
    assert scalar.root == LinkSelector(entity=None, names="literal[0]")
    assert scalar.resolve(SceneEntityMap()) == "literal[0]"
    for names in (("literal[0]",), ("second", "first")):
        selection = BodySelector(entity=None, names=names)
        assert selection.root == LinkSelector(entity=None, names=names)
        assert selection.resolve(SceneEntityMap()) == names
