# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias

import motrixsim as mtx
import numpy as np
import torch

from motrix_env_core.perf import active_perf_scope
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.read import ReadProgram, SimDataQuery, SimDataQueryCompiler

FloatArray: TypeAlias = np.ndarray
_NativeTargets: TypeAlias = tuple[str | int | bool | tuple[int, int], ...]
_NativeIdentity: TypeAlias = tuple[
    type[mtx.query.QuerySource], _NativeTargets, tuple[int, ...] | None, Literal["direct", "camera"]
]


def _c_element_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [0] * len(shape)
    stride = 1
    for index in range(len(shape) - 1, -1, -1):
        strides[index] = stride
        stride *= shape[index]
    return tuple(strides)


def _arena_view(
    arena: np.ndarray,
    num_envs: int,
    row_width: int,
    element_offset: int,
    trailing_shape: tuple[int, ...],
) -> np.ndarray:
    """Build one read-only logical view of shape ``(num_envs, *trailing_shape)`` over the arena."""
    itemsize = arena.dtype.itemsize
    strides = (row_width, *_c_element_strides(trailing_shape))
    view = np.ndarray(
        shape=(num_envs, *trailing_shape),
        dtype=arena.dtype,
        buffer=arena,
        offset=element_offset * itemsize,
        strides=tuple(stride * itemsize for stride in strides),
    )
    view.flags.writeable = False
    return view


@dataclass(frozen=True)
class _ResolvedQuery:
    key: str
    source: mtx.query.QuerySource
    # ``None`` adopts the native field shape. Scalar link and geom targets
    # omit the singleton target axis reported by the native query sources.
    trailing_shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _ResolvedHostQuery:
    # Native 1.0 query sources do not expose these effective parameters. Resolve
    # public batched getters once; cache refreshes always use actual readbacks.
    getters: tuple[Callable[[mtx.SceneData], np.ndarray], ...]
    trailing_shape: tuple[int, ...]


class _MotrixSimDataQueryCompiler(SimDataQueryCompiler):
    """Compile semantic queries into one MotrixSim physical read program."""

    def __init__(
        self,
        model: mtx.SceneModel,
        source: mtx.SceneData,
        declared: Mapping[str, SimDataQuery],
        canonical_keys: Mapping[str, str],
        entity_map: SceneEntityMap,
    ) -> None:
        self._cameras = {
            name: model.sensors[index]
            for index, name in enumerate(model.sensors.names)
            if isinstance(model.sensors[index], mtx.RaycastCameraSensor)
        }
        self._camera_sources: dict[str, str] = {}
        self._image_views: dict[str, tuple[str, int, int, int, int, int]] = {}
        self._model = model
        self._source = source
        self._declared = declared
        self._canonical_keys = dict(canonical_keys)
        self._entity_map = entity_map
        self._resolved: dict[str, _ResolvedQuery] = {}

    @property
    def entity_map(self) -> SceneEntityMap:
        return self._entity_map

    def _begin_compile(self) -> None:
        self._resolved = {}
        self._native_keys: dict[_NativeIdentity, str] = {}
        self._host_keys: dict[tuple[str, str | tuple[str, ...]], str] = {}
        self._host: dict[str, _ResolvedHostQuery] = {}
        self._camera_sources = {}
        self._image_views = {}
        self._body_collections: dict[str, tuple[str, ...]] = {}

    def _build_program(self) -> ReadProgram:
        for key, canonical in self._canonical_keys.items():
            while canonical != self._canonical_keys[canonical]:
                canonical = self._canonical_keys[canonical]
            self._canonical_keys[key] = canonical
        native = tuple(self._resolved.values())
        if any(isinstance(query.source, mtx.query.LinkNetContactForces) for query in native):
            self._model.reports.contact_forces = True
        plan = self._model.compile_query({query.key: query.source for query in native})
        program = plan.allocate(self._source)
        read = _BatchQueryRead(program, self._resolved)
        return _MotrixSimReadProgram(
            read,
            self._source,
            declared=self._declared,
            canonical_keys=self._canonical_keys,
            image_views=self._image_views,
            host=self._host,
            body_collections=self._body_collections,
        )

    def _record(
        self,
        key: str,
        source: mtx.query.QuerySource,
        targets: _NativeTargets,
        trailing_shape: tuple[int, ...] | None = None,
        *,
        view_kind: Literal["direct", "camera"] = "direct",
    ) -> None:
        identity = (type(source), targets, trailing_shape, view_kind)
        canonical = self._native_keys.setdefault(identity, key)
        self._canonical_keys[key] = canonical
        if canonical == key:
            self._resolved[key] = _ResolvedQuery(key, source, trailing_shape)

    def _record_host(
        self,
        key: str,
        family: str,
        targets: str | tuple[str, ...],
        query: _ResolvedHostQuery,
    ) -> None:
        canonical = self._host_keys.setdefault((family, targets), key)
        self._canonical_keys[key] = canonical
        if canonical == key:
            self._host[key] = query

    def compile_actuator_kp(self, key: str, actuators: tuple[str, ...]) -> None:
        targets = self._actuators(key, actuators)
        if any(not isinstance(target, mtx.PositionActuator) for target in targets):
            raise ValueError(f"Simulator query {key!r} requires position actuators for kp.")
        self._record_host(
            key,
            "actuator_kp",
            actuators,
            _ResolvedHostQuery(tuple(target.get_kp_override for target in targets), (len(targets),)),
        )

    def compile_actuator_damping(self, key: str, actuators: tuple[str, ...]) -> None:
        targets = self._actuators(key, actuators)
        if any(not isinstance(target, (mtx.PositionActuator, mtx.GeneralActuator)) for target in targets):
            raise ValueError(f"Simulator query {key!r} requires position or general actuators for damping.")
        self._record_host(
            key,
            "actuator_damping",
            actuators,
            _ResolvedHostQuery(
                tuple(
                    target.get_kd_override if isinstance(target, mtx.PositionActuator) else target.get_damping_override
                    for target in targets
                ),
                (len(targets),),
            ),
        )

    def compile_geom_friction(self, key: str, geoms: str | tuple[str, ...]) -> None:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, key, "geoms")
        targets = tuple(self._get_geom(name, key) for name in names)
        self._record_host(
            key,
            "geom_friction",
            geoms,
            _ResolvedHostQuery(
                tuple(target.get_friction_override for target in targets),
                ((3,) if isinstance(geoms, str) else (len(targets), 3)),
            ),
        )

    def compile_link_mass(self, key: str, links: str | tuple[str, ...]) -> None:
        indices = self._link_indices(key, (links,) if isinstance(links, str) else links)
        self._record_host(
            key,
            "link_mass",
            links,
            _ResolvedHostQuery(
                tuple(self._model.links[index].get_mass_override for index in indices),
                (() if isinstance(links, str) else (len(indices),)),
            ),
        )

    def compile_link_center_of_mass(self, key: str, links: str | tuple[str, ...]) -> None:
        indices = self._link_indices(key, (links,) if isinstance(links, str) else links)
        self._record_host(
            key,
            "link_center_of_mass",
            links,
            _ResolvedHostQuery(
                tuple(self._model.links[index].get_center_of_mass_override for index in indices),
                ((3,) if isinstance(links, str) else (len(indices), 3)),
            ),
        )

    def compile_joint_armature(self, key: str, joints: tuple[str, ...]) -> None:
        names = self._validate_names(joints, key, "joints")
        targets = tuple(self._get_joint(name, key) for name in names)
        self._record_host(
            key,
            "joint_armature",
            joints,
            _ResolvedHostQuery(tuple(target.get_armature_override for target in targets), (len(targets),)),
        )

    def compile_joint_damping(self, key: str, joints: tuple[str, ...]) -> None:
        names = self._validate_names(joints, key, "joints")
        targets = tuple(self._get_joint(name, key) for name in names)
        self._record_host(
            key,
            "joint_damping",
            joints,
            _ResolvedHostQuery(tuple(target.get_damping_override for target in targets), (len(targets),)),
        )

    def compile_joint_friction_loss(self, key: str, joints: tuple[str, ...]) -> None:
        names = self._validate_names(joints, key, "joints")
        targets = tuple(self._get_joint(name, key) for name in names)
        self._record_host(
            key,
            "joint_friction_loss",
            joints,
            _ResolvedHostQuery(tuple(target.get_frictionloss_override for target in targets), (len(targets),)),
        )

    def compile_actuator_force_range(self, key: str, actuators: tuple[str, ...]) -> None:
        targets = self._actuators(key, actuators)
        self._record_host(
            key,
            "actuator_force_range",
            actuators,
            _ResolvedHostQuery(tuple(target.get_force_range_override for target in targets), (len(targets), 2)),
        )

    def compile_link_inertia(self, key: str, links: str | tuple[str, ...]) -> None:
        names = self._validate_names((links,) if isinstance(links, str) else links, key, "links")
        targets = tuple(self._get_link(name, key) for name in names)
        self._record_host(
            key,
            "link_inertia",
            links,
            _ResolvedHostQuery(
                tuple(target.get_inertia_override for target in targets),
                ((6,) if isinstance(links, str) else (len(targets), 6)),
            ),
        )

    def compile_geom_contact_response(self, key: str, geoms: str | tuple[str, ...]) -> None:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, key, "geoms")
        targets = tuple(self._get_geom(name, key) for name in names)
        self._record_host(
            key,
            "geom_contact_response",
            geoms,
            _ResolvedHostQuery(
                tuple(target.get_contact_response_override for target in targets),
                ((2,) if isinstance(geoms, str) else (len(targets), 2)),
            ),
        )

    def compile_geom_contact_impedance(self, key: str, geoms: str | tuple[str, ...]) -> None:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, key, "geoms")
        targets = tuple(self._get_geom(name, key) for name in names)
        self._record_host(
            key,
            "geom_contact_impedance",
            geoms,
            _ResolvedHostQuery(
                tuple(target.get_contact_impedance_override for target in targets),
                ((5,) if isinstance(geoms, str) else (len(targets), 5)),
            ),
        )

    def _actuators(self, key: str, names: tuple[str, ...], *, allow_empty: bool = False) -> tuple[mtx.Actuator, ...]:
        names = self._validate_names(names, key, "actuators", allow_empty=allow_empty)
        targets = []
        for name in names:
            target = self._model.get_actuator(name)
            if target is None:
                raise KeyError(f"Simulator query {key!r} references unknown actuator {name!r}.")
            targets.append(target)
        return tuple(targets)

    def compile_body_joint_position(self, key: str, body: str | tuple[str, ...]) -> None:
        self._body_joint_coordinates(key, body, position=True)

    def compile_body_joint_velocity(self, key: str, body: str | tuple[str, ...]) -> None:
        self._body_joint_coordinates(key, body, position=False)

    def _body_joint_coordinates(self, key: str, body: str | tuple[str, ...], *, position: bool) -> None:
        names = self._validate_names((body,) if isinstance(body, str) else body, key, "bodies")
        targets = tuple(self._get_body(name, key) for name in names)
        widths = tuple(target.num_joint_dof_pos if position else target.num_joint_dof_vel for target in targets)
        if len(set(widths)) != 1:
            quantity = "position" if position else "velocity"
            raise ValueError(
                f"Simulator query {key!r}: body joint {quantity} requires equal DOF counts to stack tuple targets; "
                f"got {dict(zip(names, widths, strict=True))}."
            )
        source_type = mtx.query.BodyDofPosition if position else mtx.query.BodyDofVelocity
        if isinstance(body, str):
            self._record(key, source_type(body, include_base=False), (body, False))
            return
        sources = []
        for index, name in enumerate(names):
            source_key = f"{key}:body:{index}"
            while source_key in self._declared or source_key in self._resolved:
                source_key += ":"
            self._record(source_key, source_type(name, include_base=False), (name, False))
            sources.append(self._canonical_keys[source_key])
        self._body_collections[key] = tuple(sources)

    def compile_joints_position(self, key: str, joints: tuple[str, ...]) -> None:
        joints = self._one_dof_joints(key, joints, position=True)
        self._record(
            key, mtx.query.JointPosition(tuple(joint.name for joint in joints)), tuple(joint.name for joint in joints)
        )

    def compile_joints_velocity(self, key: str, joints: tuple[str, ...]) -> None:
        joints = self._one_dof_joints(key, joints, position=False)
        self._record(
            key, mtx.query.JointVelocity(tuple(joint.name for joint in joints)), tuple(joint.name for joint in joints)
        )

    def compile_links_position(self, key: str, links: str | tuple[str, ...]) -> None:
        if isinstance(links, str):
            self._atomic_link(key, links, 3, mtx.query.LinkPosition)
        else:
            self._batch_links(key, links, 3, mtx.query.LinkPosition)

    def compile_links_quaternion(self, key: str, links: str | tuple[str, ...]) -> None:
        if isinstance(links, str):
            self._atomic_link(key, links, 4, mtx.query.LinkRotation)
        else:
            self._batch_links(key, links, 4, mtx.query.LinkRotation)

    def compile_links_linear_velocity(self, key: str, links: str | tuple[str, ...]) -> None:
        if isinstance(links, str):
            self._atomic_link(key, links, 3, mtx.query.LinkLinearVelocity)
        else:
            self._batch_links(key, links, 3, mtx.query.LinkLinearVelocity)

    def compile_links_angular_velocity(self, key: str, links: str | tuple[str, ...]) -> None:
        if isinstance(links, str):
            self._atomic_link(key, links, 3, mtx.query.LinkAngularVelocity)
        else:
            self._batch_links(key, links, 3, mtx.query.LinkAngularVelocity)

    def compile_links_net_contact_force(self, key: str, links: str | tuple[str, ...]) -> None:
        if isinstance(links, str):
            self._atomic_link(key, links, 6, mtx.query.LinkNetContactForces)
        else:
            self._batch_links(key, links, 6, mtx.query.LinkNetContactForces)

    def compile_sensor_values(self, key: str, sensors: str | tuple[str, ...]) -> None:
        sensor_names = self._validate_names((sensors,) if isinstance(sensors, str) else sensors, key, "sensors")
        self._record(key, mtx.query.SensorValues(sensor_names), sensor_names)

    def compile_raycast_camera_image(self, key: str, sensor: str, field: str) -> None:
        self._validate_name(sensor, key)
        camera = self._cameras.get(sensor)
        if camera is None:
            raise KeyError(f"Query {key!r} requires a compiled raycast camera sensor named {sensor!r}.")
        if field not in ("depth", "distance", "point", "normal"):
            raise ValueError(f"Query {key!r} requests unknown camera output {field!r}.")
        if not getattr(camera.returns, field):
            raise ValueError(f"Camera {sensor!r} does not enable output {field!r}.")
        offset = 0
        field_offset = 0
        channels = 0
        for output in ("depth", "distance", "point", "normal"):
            if not getattr(camera.returns, output):
                continue
            width = 3 if output in ("point", "normal") else 1
            if output == field:
                field_offset, channels = offset, width
            offset += width
        source_key = self._camera_sources.get(sensor)
        if source_key is None:
            source_key = key
            self._camera_sources[sensor] = key
            self._record(key, mtx.query.SensorValues((sensor,)), (sensor,), view_kind="camera")
        self._image_views[key] = (source_key, camera.height, camera.width, offset, field_offset, channels)

    def compile_dof_position(self, key: str) -> None:
        self._record(key, mtx.query.DofPosition(), ())

    def compile_dof_velocity(self, key: str) -> None:
        self._record(key, mtx.query.DofVelocity(), ())

    def compile_actuator_ctrl(self, key: str, actuators: tuple[str, ...] | None = None) -> None:
        if actuators is None:
            self._record(key, mtx.query.ActuatorControls(), ())
        else:
            targets = self._actuators(key, actuators, allow_empty=True)
            self._record(
                key,
                mtx.query.ActuatorControls(tuple(target.name for target in targets)),
                tuple(target.name for target in targets),
            )

    def compile_geom_position(self, key: str, geoms: str | tuple[str, ...]) -> None:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, key, "geoms")
        indices = tuple(self._get_geom(name, key).index for name in names)
        self._record(
            key, mtx.query.GeomPosition(indices), indices, ((3,) if isinstance(geoms, str) else (len(indices), 3))
        )

    def compile_geom_quaternion(self, key: str, geoms: str | tuple[str, ...]) -> None:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, key, "geoms")
        indices = tuple(self._get_geom(name, key).index for name in names)
        self._record(
            key, mtx.query.GeomRotation(indices), indices, ((4,) if isinstance(geoms, str) else (len(indices), 4))
        )

    def compile_geom_linear_velocity(self, key: str, geoms: str | tuple[str, ...]) -> None:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, key, "geoms")
        indices = tuple(self._get_geom(name, key).index for name in names)
        self._record(
            key, mtx.query.GeomLinearVelocity(indices), indices, ((3,) if isinstance(geoms, str) else (len(indices), 3))
        )

    def compile_site_position(self, key: str, sites: tuple[str, ...]) -> None:
        names = self._validate_names(sites, key, "sites")
        targets = tuple(self._get_site(name, key).name for name in names)
        self._record(key, mtx.query.SitePosition(targets), targets, (len(targets), 3))

    def compile_site_quaternion(self, key: str, sites: tuple[str, ...]) -> None:
        names = self._validate_names(sites, key, "sites")
        targets = tuple(self._get_site(name, key).name for name in names)
        self._record(key, mtx.query.SiteRotation(targets), targets, (len(targets), 4))

    def compile_geom_pair_colliding(self, key: str, pairs: tuple[tuple[str, str], ...]) -> None:
        pairs = self._validate_name_pairs(pairs, key)
        indices = tuple(
            (self._get_geom(first, key).index, self._get_geom(second, key).index) for first, second in pairs
        )
        self._record(key, mtx.query.GeomPairCollision(indices), indices, (len(pairs),))

    def _atomic_link(
        self,
        key: str,
        name: str,
        width: int,
        source_type: type[mtx.query.QuerySource],
    ) -> None:
        index = self._get_link_index(self._validate_name(name, key), key)
        self._record(key, source_type((index,)), (index,), (width,))

    def _batch_links(
        self,
        key: str,
        names: tuple[str, ...],
        width: int,
        source_type: type[mtx.query.QuerySource],
    ) -> None:
        indices = self._link_indices(key, names)
        self._record(key, source_type(indices), indices, (len(indices), width))

    def _link_indices(self, key: str, names: tuple[str, ...]) -> tuple[int, ...]:
        link_names = self._validate_names(names, key, "links")
        return tuple(self._get_link_index(name, key) for name in link_names)

    @staticmethod
    def _validate_name(name: str, key: str) -> str:
        if not isinstance(name, str) or not name:
            raise ValueError(f"Simulator query {key!r} names must be non-empty strings.")
        return name

    @classmethod
    def _validate_names(
        cls,
        names: tuple[str, ...],
        key: str,
        kind: str,
        *,
        allow_empty: bool = False,
    ) -> tuple[str, ...]:
        if not isinstance(names, tuple):
            raise TypeError(f"Simulator query {key!r} {kind} must be tuple[str, ...].")
        if not names and not allow_empty:
            raise ValueError(f"Simulator query {key!r} must contain at least one {kind} entry.")
        for name in names:
            cls._validate_name(name, key)
        if len(set(names)) != len(names):
            raise ValueError(f"Simulator query {key!r} contains duplicate {kind}: {names}.")
        return names

    @staticmethod
    def _validate_name_pairs(pairs: tuple[tuple[str, str], ...], key: str) -> tuple[tuple[str, str], ...]:
        if not isinstance(pairs, tuple):
            raise TypeError(f"Simulator query {key!r} geom pairs must be tuple[tuple[str, str], ...].")
        if not pairs:
            raise ValueError(f"Simulator query {key!r} must contain at least one geom pair entry.")
        for pair in pairs:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError(f"Simulator query {key!r} geom pairs must contain two-name tuples.")
            if any(not isinstance(name, str) or not name for name in pair):
                raise TypeError(f"Simulator query {key!r} geom pairs must contain non-empty string names.")
        if len(set(pairs)) != len(pairs):
            raise ValueError(f"Simulator query {key!r} contains duplicate geom pairs: {pairs}.")
        return pairs

    def _one_dof_joints(self, key: str, names: tuple[str, ...], *, position: bool) -> tuple[mtx.Joint, ...]:
        joint_names = self._validate_names(names, key, "joints")
        joints = []
        for name in joint_names:
            joint = self._model.get_joint(name)
            if joint is None:
                raise KeyError(f"Simulator query {key!r} references unknown joint {name!r}.")
            width = joint.num_dof_pos if position else joint.num_dof_vel
            if width != 1:
                quantity = "position" if position else "velocity"
                raise ValueError(
                    f"Simulator query {key!r} joint {name!r} has {width} {quantity} DOFs; exactly one is required."
                )
            joints.append(joint)
        return tuple(joints)

    def _get_joint(self, name: str, key: str) -> mtx.Joint:
        joint = self._model.get_joint(name)
        if joint is None:
            raise KeyError(f"Simulator query {key!r} references unknown joint {name!r}.")
        return joint

    def _get_link(self, name: str, key: str) -> mtx.Link:
        return self._model.links[self._get_link_index(name, key)]

    def _get_body(self, name: str, key: str) -> mtx.Body:
        body = self._model.get_body(name)
        if body is None:
            raise KeyError(f"Simulator query {key!r} references unknown body {name!r}.")
        return body

    def _get_site(self, name: str, key: str) -> mtx.Site:
        site = self._model.get_site(name)
        if site is None:
            raise KeyError(f"Simulator query {key!r} references unknown site {name!r}.")
        return site

    def _get_geom(self, name: str, key: str) -> mtx.Geom:
        geom = self._model.get_geom(name)
        if geom is None:
            raise KeyError(f"Simulator query {key!r} references unknown geom {name!r}.")
        return geom

    def _get_link_index(self, name: str, key: str) -> int:
        link = self._model.get_link(name)
        if link is None:
            raise KeyError(f"Simulator query {key!r} references unknown link {name!r}.")
        return link.index


@dataclass(frozen=True)
class _BatchQueryRead:
    """One native batch query program and its resolved semantic fields."""

    program: mtx.query.QueryProgram
    resolved: Mapping[str, _ResolvedQuery]


class _MotrixSimReadProgram(ReadProgram):
    """Executable batch-query program bound to one MotrixSim scene state.

    Native fields alias the program-owned native buffer. Effective physical
    parameters use a separate program-owned host arena filled by public batched
    getters: getter output is copied, while served tensors alias stable storage.
    Every execution reads actual parameter values for the selected rows.
    Core adds caching when this program is compiled through a backend.
    """

    def __init__(
        self,
        read: _BatchQueryRead,
        source: mtx.SceneData,
        declared: Mapping[str, SimDataQuery],
        canonical_keys: Mapping[str, str],
        image_views: Mapping[str, tuple[str, int, int, int, int, int]],
        host: Mapping[str, _ResolvedHostQuery],
        body_collections: Mapping[str, tuple[str, ...]],
    ) -> None:
        self._read = read
        self._source = source
        self._declared = dict(declared)
        num_envs = int(source.shape[0])
        arena = read.program.buffer.reshape(-1)
        row_width = read.program.buffer.shape[-1]
        self._views: dict[str, FloatArray] = {}
        for field in read.program.fields:
            query = read.resolved[field.name]
            shape = query.trailing_shape
            if shape is None:
                shape = tuple(field.shape)
            self._views[field.name] = _arena_view(
                arena,
                num_envs,
                row_width,
                field.offset,
                shape,
            )
        self._host = host
        self._parameter_arena = torch.zeros(
            (num_envs, sum(int(np.prod(query.trailing_shape)) for query in host.values())), dtype=torch.float32
        )
        parameter_views: dict[str, torch.Tensor] = {}
        offset = 0
        for key, query in host.items():
            width = int(np.prod(query.trailing_shape))
            parameter_views[key] = self._parameter_arena[:, offset : offset + width].view(
                num_envs, *query.trailing_shape
            )
            offset += width
        # Camera fields alias a single native pixel-major sensor read. Slice
        # before squeezing so vector/scalar views retain the native row stride.
        raw_views = dict(self._views)
        for key, (source_key, height, width, stride, offset, channels) in image_views.items():
            pixels = raw_views[source_key].reshape(num_envs, height, width, stride)
            view = pixels[..., offset : offset + channels]
            self._views[key] = view[..., 0] if channels == 1 else view
        # Duplicate declarations alias the canonical region: one physical read.
        for alias, canonical in canonical_keys.items():
            if alias != canonical and canonical in self._views:
                self._views[alias] = self._views[canonical]
        for key, view in self._views.items():
            if view.dtype != np.float32:
                raise RuntimeError(f"Program view for simulator query {key!r} must be float32, got {view.dtype}.")
            if view.shape[0] != num_envs:
                raise RuntimeError(
                    f"Program view for simulator query {key!r} must have "
                    f"leading dimension {num_envs}, got {view.shape}."
                )
        # Public views are torch tensors aliasing the same arena storage; the
        # numpy arena stays private to the backend bridge. Aliased keys
        # (duplicate declarations) share one tensor object. Torch has no
        # read-only tensor flag and ``from_numpy`` drops the numpy
        # non-writeable mark (with a warning), so the read-only contract
        # lives on ``view``; only the read program may write the arena.
        self._tensors: dict[str, torch.Tensor] = {}
        tensors_by_view: dict[int, torch.Tensor] = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            for key, view in self._views.items():
                self._tensors[key] = tensors_by_view.setdefault(id(view), torch.from_numpy(view))
        self._tensors.update(parameter_views)
        # MotrixSim exposes body coordinates only as single-body native sources.
        # Copy those sources into one stable collection arena, never borrowed
        # simulator state; collection layout stays (rows, bodies, coordinates).
        self._body_collections = {
            key: tuple(self._tensors[source] for source in sources) for key, sources in body_collections.items()
        }
        self._body_arena = torch.zeros(
            (num_envs, sum(len(sources) * sources[0].shape[-1] for sources in self._body_collections.values())),
            dtype=torch.float32,
        )
        offset = 0
        for key, sources in self._body_collections.items():
            width = len(sources) * sources[0].shape[-1]
            self._tensors[key] = self._body_arena[:, offset : offset + width].view(
                num_envs, len(sources), sources[0].shape[-1]
            )
            offset += width
        for alias, canonical in canonical_keys.items():
            if alias != canonical:
                self._tensors[alias] = self._tensors[canonical]
        self._tensors = {key: self._tensors[key] for key in declared}

    @property
    def arena_bytes(self) -> int:
        return int(
            self._read.program.buffer.nbytes
            + self._parameter_arena.numel() * self._parameter_arena.element_size()
            + self._body_arena.numel() * self._body_arena.element_size()
        )

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self._tensors)

    def query(self, key: str) -> SimDataQuery:
        return self._declared[key]

    def view(self, key: str) -> torch.Tensor:
        """Return the zero-copy tensor view over the private simulator read arena.

        The returned tensor is a read-only input by contract: ``execute``
        rewrites the arena in place, and callers must never write through the
        view — torch cannot mark it non-writeable, and a stray store would
        corrupt the arena until the next read.
        """
        return self._tensors[key]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is not None and (env_ids.dtype not in (torch.int32, torch.int64) or env_ids.ndim != 1):
            raise TypeError("Partial simulator read env_ids must be a one-dimensional integer tensor.")
        ids = None if env_ids is None else env_ids.detach().cpu().contiguous().to(torch.int64).numpy()
        # One native call writes the authoritative arena — the full batch, or
        # only the rows selected by env_ids. The perf scope nests under the
        # caller's stage (e.g. transition/reset in the console timing tree).
        with active_perf_scope("read"):
            self._read.program.execute(self._source, env_ids=ids)
            rows = slice(None) if ids is None else torch.from_numpy(ids)
            for key, sources in self._body_collections.items():
                for column, values in enumerate(sources):
                    self._tensors[key][rows, column] = values[rows]
            if self._host and (ids is None or ids.size):
                self._read_parameters(None if ids is None else torch.from_numpy(ids), self._tensors)

    def _read_parameters(self, env_ids: torch.Tensor | None, destinations: Mapping[str, torch.Tensor]) -> None:
        # Only the native bridge uses NumPy; core coordinates cached executions.
        if env_ids is None:
            source = self._source
            mask = None
        else:
            mask = np.zeros(self._source.shape[0], dtype=bool)
            mask[env_ids.cpu().numpy()] = True
            source = self._source.get(mask)
        for key, query in self._host.items():
            destination = destinations[key].numpy().reshape(self._source.shape[0], len(query.getters), -1)
            for column, getter in enumerate(query.getters):
                values = getter(source).reshape(source.shape[0], -1)
                if mask is None:
                    np.copyto(destination[:, column], values)
                else:
                    destination[mask, column] = values


def compile_read_program(
    model: mtx.SceneModel,
    source: mtx.SceneData,
    queries: Mapping[str, SimDataQuery],
    *,
    entity_map: SceneEntityMap,
) -> ReadProgram:
    """Compile live native reads; cache coordination belongs to core."""
    # Memory planning is backend-owned: collapse equal declarations onto
    # one region, then serve every declared key as an alias of it.
    canonical_queries: dict[str, SimDataQuery] = {}
    canonical_keys: dict[str, str] = {}
    for key, query in queries.items():
        duplicate = next((c for c, q in canonical_queries.items() if q == query), None)
        canonical_keys[key] = key if duplicate is None else duplicate
        if duplicate is None:
            canonical_queries[key] = query
    compiler = _MotrixSimDataQueryCompiler(model, source, queries, canonical_keys, entity_map)
    return compiler.compile(canonical_queries)
