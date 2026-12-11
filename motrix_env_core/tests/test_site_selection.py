# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Site ownership and ordered collections resolve before numerical execution."""

from unittest.mock import Mock

import pytest

from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.read import SimDataQueryCompiler, SitePositionQuery, SiteQuaternionQuery
from motrix_env_core.sim.selection.site import SiteSelector


@pytest.fixture
def entity_map() -> SceneEntityMap:
    return SceneEntityMap(
        entities={
            "robot": EntityNames(sites={"base": "robot/base", "left": "robot/left", "right": "robot/right"}),
            "target": EntityNames(sites={"tip": "target/tip"}),
            "empty": EntityNames(),
        }
    )


def test_site_selection_maps_local_names_and_preserves_requested_order(entity_map: SceneEntityMap) -> None:
    assert SiteSelector().resolve(entity_map) == ("robot/base", "robot/left", "robot/right")
    assert SiteSelector(names=("right", "left")).resolve(entity_map) == ("robot/right", "robot/left")
    assert SiteSelector(patterns=("right", "left")).resolve(entity_map) == ("robot/left", "robot/right")
    assert SiteSelector(patterns=("right", "left"), preserve_order=True).resolve(entity_map) == (
        "robot/right",
        "robot/left",
    )
    assert SiteSelector(entity="target").resolve(entity_map) == ("target/tip",)
    assert SiteSelector(entity=None, names=("target/tip", "robot/right")).resolve(entity_map) == (
        "target/tip",
        "robot/right",
    )


@pytest.mark.parametrize(
    "selection,message",
    [
        (SiteSelector(entity="missing"), "unknown entity"),
        (SiteSelector(entity="empty"), "no selectable names"),
        (SiteSelector(names=("tip",)), "unknown name"),
        (SiteSelector(names=("robot/left",)), "unknown name"),
        (SiteSelector(names=()), "names must not be empty"),
        (SiteSelector(names=("left", "left")), "duplicate name"),
        (SiteSelector(patterns=("missing",)), "matches no names"),
        (SiteSelector(patterns=("left", ".*")), "overlaps"),
        (SiteSelector(names=("left",), patterns=("left",)), "mutually exclusive"),
        (SiteSelector(entity=None), "explicit engine names"),
        (SiteSelector(entity=None, names=("tip",), patterns=(".*",)), "explicit engine names"),
    ],
)
def test_site_selection_reports_invalid_declarations(
    entity_map: SceneEntityMap, selection: SiteSelector, message: str
) -> None:
    with pytest.raises(ValueError, match=f"observation.tip.*{message}"):
        selection.resolve(entity_map, context="observation.tip")


@pytest.mark.parametrize("names", [("right",), ("right", "left")])
@pytest.mark.parametrize(
    "query_type,hook", [(SitePositionQuery, "compile_site_position"), (SiteQuaternionQuery, "compile_site_quaternion")]
)
def test_site_queries_compile_mapped_collections_without_squeezing_singletons(
    entity_map: SceneEntityMap,
    names: tuple[str, ...],
    query_type: type[SitePositionQuery] | type[SiteQuaternionQuery],
    hook: str,
) -> None:
    selection = SiteSelector(names=names)
    query = query_type(selection=selection)
    original_hash = hash(query)
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = entity_map
    query.compile_with(compiler, key="tip")
    getattr(compiler, hook).assert_called_once_with("tip", tuple(f"robot/{name}" for name in names))
    assert hash(query) == original_hash
