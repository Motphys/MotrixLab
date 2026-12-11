# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Exact engine selections preserve scalar, collection, and relation targets."""

from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import pytest

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.read import (
    GeomLinearVelocityQuery,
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
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.selection.site import SiteSelector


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
    query.compile_with(compiler, key="signal")
    getattr(compiler, hook).assert_called_once_with("signal", *targets)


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
    query.compile_with(compiler, key="signal")
    getattr(compiler, hook).assert_called_once_with("signal", names)
    assert query.selection is selection
    assert hash(query) == original_hash


def test_declarations_are_frozen_and_stay_hashable_across_dispatch() -> None:
    query = LinkNetContactForceQuery(selection=LinkSelector(entity=None, names=("scene/link",)))
    original_hash = hash(query)
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap()
    query.compile_with(compiler, key="signal")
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
    query_type(selection=selector).compile_with(compiler, key="signal")
    name = selector.names
    getattr(compiler, hook).assert_called_once_with("signal", name)


def test_camera_requires_scalar_selection_before_backend_dispatch() -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = SceneEntityMap()
    query = RaycastCameraImageQuery(selection=SensorSelector(names=("camera",)))
    with pytest.raises(ValueError, match="camera selection"):
        query.compile_with(compiler, key="image")
    compiler.compile_raycast_camera_image.assert_not_called()
