# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time selectors protect entity scope, ordering, and declaration errors."""

from dataclasses import FrozenInstanceError, replace

import pytest

from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomCartesianSelector, GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.selection.site import SiteSelector


def _names(names: tuple[str, ...]) -> EntityNames:
    return EntityNames(joints={name: name for name in names}, links={name: name for name in names})


@pytest.fixture
def model() -> SceneEntityMap:
    return SceneEntityMap(
        entities={
            "robot": _names(("left_knee", "right_hip", "left_hip", "right_knee", "hinge[0]")),
            "other": _names(("other_only", "left_hip")),
            "empty": _names(()),
        }
    )


@pytest.fixture(params=[JointSelector, LinkSelector], ids=["joints", "links"])
def selector_type(request: pytest.FixtureRequest) -> type[JointSelector] | type[LinkSelector]:
    return request.param


def test_all_uses_only_entity_model_order(
    model: SceneEntityMap, selector_type: type[JointSelector] | type[LinkSelector]
) -> None:
    assert selector_type().resolve(model) == tuple(model.entities["robot"].joints)
    assert selector_type(entity="other", patterns=(".*",)).resolve(model) == ("other_only", "left_hip")


@pytest.mark.parametrize("preserve_order", [False, True])
def test_exact_names_are_literal_and_keep_declared_order(
    model: SceneEntityMap, selector_type: type[JointSelector] | type[LinkSelector], preserve_order: bool
) -> None:
    selector = selector_type(names=("hinge[0]", "left_hip", "left_knee"), preserve_order=preserve_order)
    assert selector.resolve(model) == ("hinge[0]", "left_hip", "left_knee")


@pytest.mark.parametrize(
    ("preserve_order", "expected"),
    [
        (False, ("left_knee", "right_hip", "left_hip", "right_knee")),
        (True, ("right_hip", "right_knee", "left_knee", "left_hip")),
    ],
)
def test_regex_order_and_group_internal_order(
    model: SceneEntityMap,
    selector_type: type[JointSelector] | type[LinkSelector],
    preserve_order: bool,
    expected: tuple[str, ...],
) -> None:
    selector = selector_type(patterns=("right_.*", "left_.*"), preserve_order=preserve_order)
    assert selector.resolve(model) == expected


@pytest.mark.parametrize(
    ("names", "patterns", "entity", "message"),
    [
        (("left_hip",), ("left_.*",), "robot", "mutually exclusive"),
        ((), None, "robot", "names must not be empty"),
        (None, (), "robot", "patterns must not be empty"),
        (None, None, "empty", "no selectable names"),
        (None, (".*",), "empty", "matches no names"),
        (("left_hip", "left_hip"), None, "robot", "duplicate name"),
        (("other_only",), None, "robot", "unknown name"),
        (("left_.*",), None, "robot", "unknown name"),
        (None, ("other_.*",), "robot", "matches no names"),
        (None, ("left",), "robot", "matches no names"),
        (None, ("hip",), "robot", "matches no names"),
        (None, ("left_.*", "missing"), "robot", "matches no names"),
        (None, ("[",), "robot", "invalid regex"),
        (None, ("left_.*", ".*_hip"), "robot", "overlaps"),
        (None, ("left_.*", "left_.*"), "robot", "overlaps"),
        (None, None, "missing", "unknown entity"),
        (None, None, "backend_root", "unknown entity"),
    ],
)
def test_invalid_selection_has_context(
    model: SceneEntityMap,
    selector_type: type[JointSelector] | type[LinkSelector],
    names: tuple[str, ...] | None,
    patterns: tuple[str, ...] | None,
    entity: str,
    message: str,
) -> None:
    selector = selector_type(entity=entity, names=names, patterns=patterns)
    with pytest.raises(ValueError, match=message) as error:
        selector.resolve(model, context="reward.balance.selection")
    assert "reward.balance.selection" in str(error.value)


def test_default_error_context(model: SceneEntityMap, selector_type: type[JointSelector] | type[LinkSelector]) -> None:
    with pytest.raises(ValueError, match="selection:.*unknown entity"):
        selector_type(entity="missing").resolve(model)


def test_selectors_use_distinct_metadata_axes(model: SceneEntityMap) -> None:
    model = SceneEntityMap(entities={"robot": EntityNames(joints={"joint": "joint"}, links={"link": "link"})})
    assert JointSelector().resolve(model) == ("joint",)
    assert LinkSelector().resolve(model) == ("link",)
    with pytest.raises(ValueError, match="unknown name"):
        JointSelector(names=("link",)).resolve(model)
    with pytest.raises(ValueError, match="unknown name"):
        LinkSelector(names=("joint",)).resolve(model)


@pytest.mark.parametrize("selector_type", [JointSelector, GeomSelector, LinkSelector, SiteSelector])
def test_engine_names_are_exact_and_preserve_declared_order(
    model: SceneEntityMap,
    selector_type: type[JointSelector] | type[GeomSelector] | type[LinkSelector] | type[SiteSelector],
) -> None:
    names = ("engine_hinge[0]", "engine_left_hip")
    assert selector_type(entity=None, names=names).resolve(model) == names


@pytest.mark.parametrize("selector_type", [JointSelector, GeomSelector, LinkSelector, SiteSelector])
@pytest.mark.parametrize("names, patterns", [(None, None), (None, (".*",)), (("engine_joint",), (".*",))])
def test_engine_selection_requires_explicit_names_without_discovery(
    model: SceneEntityMap,
    selector_type: type[JointSelector] | type[GeomSelector] | type[LinkSelector] | type[SiteSelector],
    names: tuple[str, ...] | None,
    patterns: tuple[str, ...] | None,
) -> None:
    with pytest.raises(ValueError, match="engine selection.*explicit engine names"):
        selector_type(entity=None, names=names, patterns=patterns).resolve(model, context="engine selection")


def test_single_link_selectors_resolve_entity_root_or_exact_engine_name() -> None:
    model = SceneEntityMap(root_links={"robot": "prefixed_base"})
    assert RootLinkSelector("robot").resolve(model) == "prefixed_base"
    assert LinkSelector(entity=None, names="exact[0]").resolve(model) == "exact[0]"


def test_scalar_engine_sensor_preserves_literal_name() -> None:
    assert SensorSelector(names="exact[0]").resolve(SceneEntityMap()) == "exact[0]"


def test_engine_collections_preserve_declared_order() -> None:
    names = ("second[0]", "first")
    assert SensorSelector(names).resolve(SceneEntityMap()) == names
    assert BodySelector(entity=None, names=names).resolve(SceneEntityMap()) == names


def test_link_excludes_filter_resolved_names_by_exact_and_regex(model: SceneEntityMap) -> None:
    assert LinkSelector(exclude=("left_knee", r".*_hip")).resolve(model) == ("right_knee", "hinge[0]")
    assert LinkSelector(
        entity=None, names=("engine_left_knee", "engine_right_knee"), exclude=(r"engine_left.*",)
    ).resolve(model) == ("engine_right_knee",)
    missing = LinkSelector(exclude=("missing",))
    assert missing.resolve(model) == ("left_knee", "right_hip", "left_hip", "right_knee", "hinge[0]")
    with pytest.raises(ValueError, match="invalid exclude regex"):
        LinkSelector(exclude=("(",)).resolve(model, context="reward.contact")
    with pytest.raises(ValueError, match="removed every selected name") as error:
        LinkSelector(exclude=(".*",)).resolve(model, context="reward.contact")
    assert "reward.contact" in str(error.value)


def test_geom_pair_selections_preserve_pair_and_cartesian_order() -> None:
    model = SceneEntityMap(
        entities={
            "robot": EntityNames(geoms={"left": "robot_left", "right": "robot_right"}),
            "floor": EntityNames(geoms={"near": "floor_near", "far": "floor_far"}),
        }
    )
    pairs = (("robot_right", "floor_far"), ("robot_left", "floor_near"), ("robot_right", "floor_far"))
    assert GeomPairSelector(pairs).resolve(model) == pairs
    selection = GeomCartesianSelector(
        first=GeomSelector(names=("right", "left")), second=GeomSelector("floor", names=("far", "near"))
    )
    assert selection.resolve(model) == (
        ("robot_right", "floor_far"),
        ("robot_right", "floor_near"),
        ("robot_left", "floor_far"),
        ("robot_left", "floor_near"),
    )


def test_frozen_selector_is_reusable_without_model_or_declaration_mutation(
    model: SceneEntityMap, selector_type: type[JointSelector] | type[LinkSelector]
) -> None:
    selector = selector_type(patterns=("left_.*",))
    before = dict(model.entities)
    assert selector.resolve(model) == ("left_knee", "left_hip")
    assert replace(selector, entity="other").resolve(model) == ("left_hip",)
    changed_model = replace(model, entities={"robot": _names(("left_ankle", "left_hip"))})
    assert selector.resolve(changed_model) == ("left_ankle", "left_hip")
    assert selector.resolve(model) == ("left_knee", "left_hip")
    assert selector == selector_type(patterns=("left_.*",))
    assert model.entities == before
    with pytest.raises(FrozenInstanceError):
        selector.preserve_order = True


@pytest.mark.parametrize("selector_type", [LinkSelector, GeomSelector])
def test_scalar_names_validate_and_map_entity_local_targets(selector_type) -> None:
    mapping = SceneEntityMap(
        entities={"robot": EntityNames(links={"foot": "robot/foot"}, geoms={"foot": "robot/foot"})}
    )
    assert selector_type(names="foot").resolve(mapping) == "robot/foot"
    assert selector_type(names=("foot",)).resolve(mapping) == ("robot/foot",)
    with pytest.raises(ValueError, match="unknown name"):
        selector_type(names="missing").resolve(mapping)
    for entity in ("robot", None):
        with pytest.raises(ValueError):
            selector_type(entity=entity, names="foot", patterns=(".*",)).resolve(mapping)


@pytest.mark.parametrize("names", ["foot", ("foot",)])
def test_link_exclusions_use_local_names_before_scene_mapping(names) -> None:
    mapping = SceneEntityMap(entities={"robot": EntityNames(links={"foot": "robot/foot"})})
    with pytest.raises(ValueError, match="removed every"):
        LinkSelector(names=names, exclude=("foot",)).resolve(mapping)


def test_cartesian_geom_selection_treats_scalar_as_one_target() -> None:
    selection = GeomCartesianSelector(
        first=GeomSelector(entity=None, names="foot"),
        second=GeomSelector(entity=None, names=("floor", "wall")),
    )
    assert selection.resolve(SceneEntityMap()) == (("foot", "floor"), ("foot", "wall"))
