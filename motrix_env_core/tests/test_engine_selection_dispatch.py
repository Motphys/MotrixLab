# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Exact engine selections preserve scalar, collection, and relation targets."""

from dataclasses import FrozenInstanceError
from unittest.mock import Mock, patch

import pytest

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.read import (
    GeomLinearVelocityQuery,
    GeomPairCollidingQuery,
    GeomPositionQuery,
    GeomQuaternionQuery,
    LinkNetContactForceQuery,
    RaycastCameraImageQuery,
    SensorValuesQuery,
    SimDataQuery,
    SimDataQueryCompiler,
    SitePositionQuery,
    SiteQuaternionQuery,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomCartesianSelector, GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_env_core.sim.write import (
    ActuatorDampingWrite,
    ActuatorKpWrite,
    GeomFrictionWrite,
    LinkComWrite,
    LinkMassWrite,
    SimWrite,
)


@pytest.mark.parametrize(
    "query,hook,targets",
    [
        (
            RaycastCameraImageQuery(selection=SensorSelector(names="scene/camera"), field="normal"),
            "compile_raycast_camera_image",
            ("scene/camera", "normal"),
        ),
        (
            SensorValuesQuery(selection=SensorSelector(names=("scene/second", "scene/first"))),
            "compile_sensor_values",
            (("scene/second", "scene/first"),),
        ),
        (
            LinkNetContactForceQuery(selection=LinkSelector(entity=None, names="scene/link")),
            "compile_links_net_contact_force",
            ("scene/link",),
        ),
        (
            LinkNetContactForceQuery(selection=LinkSelector(entity=None, names=("scene/link",))),
            "compile_links_net_contact_force",
            (("scene/link",),),
        ),
        (
            LinkNetContactForceQuery(selection=LinkSelector(entity=None, names=("scene/second", "scene/first"))),
            "compile_links_net_contact_force",
            (("scene/second", "scene/first"),),
        ),
        (
            LinkNetContactForceQuery(
                selection=LinkSelector(entity=None, names=("scene/second", "scene/first"), exclude=("scene/second",))
            ),
            "compile_links_net_contact_force",
            (("scene/first",),),
        ),
    ],
)
def test_engine_query_dispatch_preserves_target_layout_and_declaration(
    query: SimDataQuery, hook: str, targets: tuple
) -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap()
    query.compile_with(compiler)
    getattr(compiler, hook).assert_called_once_with(*targets)


@pytest.mark.parametrize("names", [("scene/first",), ("scene/second", "scene/first")])
@pytest.mark.parametrize(
    "query_type,selector_type,hook",
    [
        (GeomPositionQuery, GeomSelector, "compile_geom_position"),
        (GeomQuaternionQuery, GeomSelector, "compile_geom_quaternion"),
        (GeomLinearVelocityQuery, GeomSelector, "compile_geom_linear_velocity"),
        (SitePositionQuery, SiteSelector, "compile_site_position"),
        (SiteQuaternionQuery, SiteSelector, "compile_site_quaternion"),
    ],
)
def test_engine_geom_and_site_dispatch_keeps_singleton_and_multiple_targets(
    names: tuple[str, ...],
    query_type: type[SimDataQuery],
    selector_type: type[GeomSelector] | type[SiteSelector],
    hook: str,
) -> None:
    selection = selector_type(entity=None, names=names)
    query = query_type(selection=selection)
    original_hash = hash(query)
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap()
    query.compile_with(compiler)
    getattr(compiler, hook).assert_called_once_with(names)
    assert query.selection is selection
    assert hash(query) == original_hash


def test_declarations_are_frozen_and_stay_hashable_across_dispatch() -> None:
    query = LinkNetContactForceQuery(selection=LinkSelector(entity=None, names=("scene/link",)))
    original_hash = hash(query)
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap()
    query.compile_with(compiler)
    assert hash(query) == original_hash
    with pytest.raises(FrozenInstanceError):
        query.selection = query.selection


@pytest.mark.parametrize(
    "query_type,selector,hook",
    [
        (SensorValuesQuery, SensorSelector(names="imu"), "compile_sensor_values"),
        (GeomPositionQuery, GeomSelector(entity=None, names="foot"), "compile_geom_position"),
        (GeomQuaternionQuery, GeomSelector(entity=None, names="foot"), "compile_geom_quaternion"),
    ],
)
def test_reads_preserve_scalar_names(query_type, selector, hook) -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap()
    query_type(selection=selector).compile_with(compiler)
    name = selector.names
    getattr(compiler, hook).assert_called_once_with(name)


@pytest.mark.parametrize(
    "selection,property_name,query_type",
    [
        (GeomSelector(names="foot"), "position", GeomPositionQuery),
        (GeomSelector(names=("foot",)), "position", GeomPositionQuery),
        (GeomSelector(names="foot"), "quaternion", GeomQuaternionQuery),
        (GeomSelector(names=("foot",)), "quaternion", GeomQuaternionQuery),
        (GeomSelector(names="foot"), "linear_velocity", GeomLinearVelocityQuery),
        (GeomSelector(names=("foot",)), "linear_velocity", GeomLinearVelocityQuery),
        (SiteSelector(names=("tip",)), "position", SitePositionQuery),
        (SiteSelector(names=("tip",)), "quaternion", SiteQuaternionQuery),
        (SensorSelector(names="imu"), "values", SensorValuesQuery),
        (SensorSelector(names=("imu",)), "values", SensorValuesQuery),
        (GeomPairSelector(pairs=(("foot", "floor"),)), "colliding", GeomPairCollidingQuery),
        (
            GeomCartesianSelector(first=GeomSelector(names=("foot",)), second=GeomSelector(entity="floor")),
            "colliding",
            GeomPairCollidingQuery,
        ),
    ],
)
def test_selector_read_properties_borrow_selection_without_resolving_or_caching(
    selection: GeomSelector | SiteSelector | SensorSelector | GeomPairSelector | GeomCartesianSelector,
    property_name: str,
    query_type: type[SimDataQuery],
) -> None:
    with patch.object(type(selection), "resolve", side_effect=AssertionError("declarations must not resolve")):
        query = getattr(selection, property_name)
        repeated = getattr(selection, property_name)
    assert type(query) is query_type
    assert query.selection is selection
    assert query == query_type(selection=selection)
    assert repeated == query
    assert repeated is not query
    assert hash(query) == hash(repeated)
    with pytest.raises(FrozenInstanceError):
        query.selection = selection


@pytest.mark.parametrize(
    "selection,property_name,write_type",
    [
        (ActuatorSelector(names=("motor",)), "kp", ActuatorKpWrite),
        (ActuatorSelector(names=("motor",)), "damping", ActuatorDampingWrite),
        (GeomSelector(names="foot"), "friction", GeomFrictionWrite),
        (GeomSelector(names=("foot",)), "friction", GeomFrictionWrite),
        (LinkSelector(names="base"), "mass", LinkMassWrite),
        (LinkSelector(names=("base",)), "mass", LinkMassWrite),
        (LinkSelector(names="base"), "center_of_mass", LinkComWrite),
        (LinkSelector(names=("base",)), "center_of_mass", LinkComWrite),
    ],
)
def test_selector_write_properties_borrow_selection_without_resolving_or_caching(
    selection: ActuatorSelector | GeomSelector | LinkSelector,
    property_name: str,
    write_type: type[SimWrite],
) -> None:
    with patch.object(type(selection), "resolve", side_effect=AssertionError("declarations must not resolve")):
        write = getattr(selection.write, property_name)
        repeated = getattr(selection.write, property_name)
    assert type(write) is write_type
    assert write.selection is selection
    assert write == write_type(selection=selection)
    assert repeated == write
    assert repeated is not write
    assert hash(write) == hash(repeated)
    with pytest.raises(FrozenInstanceError):
        write.selection = selection


def test_camera_requires_scalar_selection_before_backend_dispatch() -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap()
    query = RaycastCameraImageQuery(selection=SensorSelector(names=("camera",)))
    with pytest.raises(ValueError, match="[Cc]amera selection"):
        query.compile_with(compiler)
    compiler.compile_raycast_camera_image.assert_not_called()


@pytest.mark.parametrize(
    ("preserve_order", "expected"),
    [(False, ("FR_pos", "FL_pos")), (True, ("FL_pos", "FR_pos"))],
)
def test_sensor_patterns_compile_in_selected_order(preserve_order: bool, expected: tuple[str, ...]) -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap(sensor_names=("gyro", "FR_pos", "FL_pos", "RL_pos"))
    selector = SensorSelector(patterns=("FL_.*", "FR_.*"), preserve_order=preserve_order)
    selector.values.compile_with(compiler)
    compiler.compile_sensor_values.assert_called_once_with(expected)


@pytest.mark.parametrize(
    ("selector", "message"),
    [
        (SensorSelector(names="FL_pos", patterns=("FL_.*",)), "mutually exclusive"),
        (SensorSelector(patterns=("missing.*",)), "matches no names"),
        (SensorSelector(patterns=(".*_pos", "FL_.*")), "overlaps"),
        (SensorSelector(patterns=("[",)), "invalid regex"),
    ],
)
def test_sensor_patterns_reject_ambiguous_or_invalid_selection(selector: SensorSelector, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        selector.resolve(SceneEntityMap(sensor_names=("FR_pos", "FL_pos")))
