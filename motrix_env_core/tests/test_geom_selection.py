# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Geom ownership and Cartesian collision targets resolve during compilation."""

from unittest.mock import Mock

import pytest

from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import SimModel
from motrix_env_core.sim.read import GeomPairCollidingQuery, SimDataQueryCompiler
from motrix_env_core.sim.selection.geom import GeomCartesianSelector, GeomPairSelector, GeomSelector
from motrix_env_core.sim.write import GeomPoseWrite, SimWriteCompiler


@pytest.fixture
def model() -> SimModel:
    return SimModel(
        entity_map=SceneEntityMap(
            entities={
                "robot": EntityNames(geoms={name: name for name in ("base", "left", "right")}),
                "floor": EntityNames(geoms={name: name for name in ("floor_a", "floor_b")}),
                "empty": EntityNames(),
            }
        ),
        query_values={},
    )


@pytest.mark.parametrize("names", ["right", ("right",), ("right", "left")])
def test_geom_pose_write_dispatch_preserves_scalar_and_ordered_targets(
    names: str | tuple[str, ...],
) -> None:
    entity_map = SceneEntityMap(entities={"robot": EntityNames(geoms={"left": "robot_left", "right": "robot_right"})})
    selection = GeomSelector(names=names)
    declaration = selection.write.pose
    assert declaration == GeomPoseWrite(selection=selection)
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = entity_map
    declaration.compile_with(compiler, "pose")
    expected = "robot_right" if isinstance(names, str) else tuple(f"robot_{name}" for name in names)
    compiler.compile_geom_pose.assert_called_once_with("pose", expected)


def test_geom_selection_order_and_entity_scope(model: SimModel) -> None:
    assert GeomSelector(names=("right", "left")).resolve(model.entity_map) == ("right", "left")
    assert GeomSelector(patterns=("right", "left")).resolve(model.entity_map) == ("left", "right")
    assert GeomSelector(patterns=("right", "left"), preserve_order=True).resolve(model.entity_map) == ("right", "left")
    assert GeomSelector(entity="floor").resolve(model.entity_map) == ("floor_a", "floor_b")


@pytest.mark.parametrize(
    "selection,message",
    [
        (GeomSelector(entity="missing"), "unknown entity"),
        (GeomSelector(entity="empty"), "no selectable names"),
        (GeomSelector(names=("floor_a",)), "unknown name"),
        (GeomSelector(names=("left", "left")), "duplicate name"),
        (GeomSelector(patterns=("missing",)), "matches no names"),
        (GeomSelector(names=("left",), patterns=("left",)), "mutually exclusive"),
    ],
)
def test_geom_selection_rejects_invalid_targets(model: SimModel, selection: GeomSelector, message: str) -> None:
    with pytest.raises(ValueError, match=f"collision.first.*{message}"):
        selection.resolve(model.entity_map, context="collision.first")


def test_collision_selectors_compile_ordered_cartesian_pairs(model: SimModel) -> None:
    first = GeomSelector(names=("right", "left"))
    second = GeomSelector(entity="floor")
    query = GeomPairCollidingQuery(selection=GeomCartesianSelector(first=first, second=second))
    original_hash = hash(query)
    expected = (("right", "floor_a"), ("right", "floor_b"), ("left", "floor_a"), ("left", "floor_b"))
    assert hash(query) == original_hash
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = model.entity_map
    query.compile_with(compiler)
    compiler.compile_geom_pair_colliding.assert_called_once_with(expected)


def test_collision_exact_pairs_preserve_order(model: SimModel) -> None:
    pairs = (("right", "floor_b"), ("left", "floor_a"))
    query = GeomPairCollidingQuery(selection=GeomPairSelector(pairs=pairs))
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = model.entity_map
    query.compile_with(compiler)
    compiler.compile_geom_pair_colliding.assert_called_once_with(pairs)


def test_collision_selection_error_identifies_product_side(model: SimModel) -> None:
    query = GeomPairCollidingQuery(
        selection=GeomCartesianSelector(first=GeomSelector(names=()), second=GeomSelector(entity="floor"))
    )
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = model.entity_map
    with pytest.raises(ValueError, match="Simulator query.*first.*names must not be empty"):
        query.compile_with(compiler)
    compiler.compile_geom_pair_colliding.assert_not_called()
