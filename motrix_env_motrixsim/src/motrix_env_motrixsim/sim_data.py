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
from motrix_env_core.sim.read import ReadProgram, ReadRef, SimDataQuery, SimDataQueryCompiler
from motrix_env_motrixsim_common.model import geom_size_dimensions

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
class _NativeRead:
    source: mtx.query.QuerySource
    # ``None`` adopts the native field shape. Scalar link and geom targets
    # omit the singleton target axis reported by the native query sources.
    trailing_shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _GetterRead:
    """Read public batched getters into stable storage, outside QuerySource."""

    getters: tuple[Callable[[mtx.SceneData], np.ndarray], ...]
    trailing_shape: tuple[int, ...]

    def read_into(self, source: mtx.SceneData, destination: torch.Tensor, rows: np.ndarray | None) -> None:
        columns = destination.numpy().reshape(destination.shape[0], len(self.getters), -1)
        for column, getter in enumerate(self.getters):
            values = getter(source).reshape(source.shape[0], -1)
            if rows is None:
                np.copyto(columns[:, column], values)
            else:
                columns[rows, column] = values


class _MotrixSimDataQueryCompiler(SimDataQueryCompiler):
    """Compile semantic queries into one MotrixSim physical read program."""

    def __init__(
        self,
        model: mtx.SceneModel,
        source: mtx.SceneData,
        entity_map: SceneEntityMap,
    ) -> None:
        self._cameras = {
            name: model.sensors[index]
            for index, name in enumerate(model.sensors.names)
            if isinstance(model.sensors[index], mtx.RaycastCameraSensor)
        }
        self._model = model
        self._source = source
        self._entity_map = entity_map
        self._native_reads: dict[ReadRef, _NativeRead] = {}

    @property
    def entity_map(self) -> SceneEntityMap:
        return self._entity_map

    def _begin_compile(self) -> None:
        self._next_ref = 0
        self._native_reads = {}
        self._native_refs: dict[_NativeIdentity, ReadRef] = {}
        self._getter_refs: dict[tuple[str, str | tuple[str, ...]], ReadRef] = {}
        self._getter_reads: dict[ReadRef, _GetterRead] = {}
        self._image_views: dict[ReadRef, tuple[ReadRef, int, int, int, int, int]] = {}
        self._camera_refs: dict[tuple[str, str], ReadRef] = {}
        self._body_collections: dict[ReadRef, tuple[ReadRef, ...]] = {}
        self._body_refs: dict[tuple[ReadRef, ...], ReadRef] = {}

    def _new_ref(self) -> ReadRef:
        ref = ReadRef(self._next_ref)
        self._next_ref += 1
        return ref

    def _build_program(self, queries: Mapping[str, SimDataQuery], bindings: Mapping[str, ReadRef]) -> ReadProgram:
        if any(isinstance(read.source, mtx.query.LinkNetContactForces) for read in self._native_reads.values()):
            self._model.reports.contact_forces = True
        # Native IDs address fields in MotrixSim's plan; logical keys bind refs
        # only at the public boundary and never enter the native namespace.
        native_reads = {f"read:{ref.index}": read for ref, read in self._native_reads.items()}
        native_plan = self._model.compile_query({name: read.source for name, read in native_reads.items()})
        native_program = native_plan.allocate(self._source)
        native = _BatchQueryRead(native_program, native_reads, {f"read:{ref.index}": ref for ref in self._native_reads})
        return _MotrixSimReadProgram(
            native,
            self._source,
            declared=queries,
            bindings=bindings,
            image_views=self._image_views,
            getter_reads=self._getter_reads,
            body_collections=self._body_collections,
        )

    def _record_native(
        self,
        source: mtx.query.QuerySource,
        targets: _NativeTargets,
        trailing_shape: tuple[int, ...] | None = None,
        *,
        view_kind: Literal["direct", "camera"] = "direct",
    ) -> ReadRef:
        identity = (type(source), targets, trailing_shape, view_kind)
        ref = self._native_refs.get(identity)
        if ref is None:
            ref = self._new_ref()
            self._native_refs[identity] = ref
            self._native_reads[ref] = _NativeRead(source, trailing_shape)
        return ref

    def _record_getter(
        self,
        family: str,
        targets: str | tuple[str, ...],
        read: _GetterRead,
    ) -> ReadRef:
        identity = (family, targets)
        ref = self._getter_refs.get(identity)
        if ref is None:
            ref = self._new_ref()
            self._getter_refs[identity] = ref
            self._getter_reads[ref] = read
        return ref

    def compile_actuator_kp(self, actuators: tuple[str, ...]) -> ReadRef:
        targets = self._actuators(actuators)
        if any(not isinstance(target, mtx.PositionActuator) for target in targets):
            raise ValueError("Simulator query requires position actuators for kp.")
        return self._record_getter(
            "actuator_kp",
            actuators,
            _GetterRead(tuple(target.get_kp_override for target in targets), (len(targets),)),
        )

    def compile_actuator_damping(self, actuators: tuple[str, ...]) -> ReadRef:
        targets = self._actuators(actuators)
        if any(not isinstance(target, (mtx.PositionActuator, mtx.GeneralActuator)) for target in targets):
            raise ValueError("Simulator query requires position or general actuators for damping.")
        return self._record_getter(
            "actuator_damping",
            actuators,
            _GetterRead(
                tuple(
                    target.get_kd_override if isinstance(target, mtx.PositionActuator) else target.get_damping_override
                    for target in targets
                ),
                (len(targets),),
            ),
        )

    def compile_geom_size(self, geoms: str | tuple[str, ...]) -> ReadRef:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, "geoms")
        targets = tuple(self._get_geom(name) for name in names)
        for geom in targets:
            geom_size_dimensions(geom)
        indices = tuple(geom.index for geom in targets)
        shape = (3,) if isinstance(geoms, str) else (len(indices), 3)
        return self._record_native(mtx.query.GeomSizeOverride(indices), indices, shape)

    def compile_geom_friction(self, geoms: str | tuple[str, ...]) -> ReadRef:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, "geoms")
        targets = tuple(self._get_geom(name) for name in names)
        return self._record_getter(
            "geom_friction",
            geoms,
            _GetterRead(
                tuple(target.get_friction_override for target in targets),
                ((3,) if isinstance(geoms, str) else (len(targets), 3)),
            ),
        )

    def compile_link_mass(self, links: str | tuple[str, ...]) -> ReadRef:
        indices = self._link_indices((links,) if isinstance(links, str) else links)
        return self._record_getter(
            "link_mass",
            links,
            _GetterRead(
                tuple(self._model.links[index].get_mass_override for index in indices),
                (() if isinstance(links, str) else (len(indices),)),
            ),
        )

    def compile_link_center_of_mass(self, links: str | tuple[str, ...]) -> ReadRef:
        indices = self._link_indices((links,) if isinstance(links, str) else links)
        return self._record_getter(
            "link_center_of_mass",
            links,
            _GetterRead(
                tuple(self._model.links[index].get_center_of_mass_override for index in indices),
                ((3,) if isinstance(links, str) else (len(indices), 3)),
            ),
        )

    def compile_joint_armature(self, joints: tuple[str, ...]) -> ReadRef:
        names = self._validate_names(joints, "joints")
        targets = tuple(self._get_joint(name) for name in names)
        return self._record_getter(
            "joint_armature",
            joints,
            _GetterRead(tuple(target.get_armature_override for target in targets), (len(targets),)),
        )

    def compile_joint_damping(self, joints: tuple[str, ...]) -> ReadRef:
        names = self._validate_names(joints, "joints")
        targets = tuple(self._get_joint(name) for name in names)
        return self._record_getter(
            "joint_damping",
            joints,
            _GetterRead(tuple(target.get_damping_override for target in targets), (len(targets),)),
        )

    def compile_joint_friction_loss(self, joints: tuple[str, ...]) -> ReadRef:
        names = self._validate_names(joints, "joints")
        targets = tuple(self._get_joint(name) for name in names)
        return self._record_getter(
            "joint_friction_loss",
            joints,
            _GetterRead(tuple(target.get_frictionloss_override for target in targets), (len(targets),)),
        )

    def compile_actuator_force_range(self, actuators: tuple[str, ...]) -> ReadRef:
        targets = self._actuators(actuators)
        return self._record_getter(
            "actuator_force_range",
            actuators,
            _GetterRead(tuple(target.get_force_range_override for target in targets), (len(targets), 2)),
        )

    def compile_link_inertia(self, links: str | tuple[str, ...]) -> ReadRef:
        names = self._validate_names((links,) if isinstance(links, str) else links, "links")
        targets = tuple(self._get_link(name) for name in names)
        return self._record_getter(
            "link_inertia",
            links,
            _GetterRead(
                tuple(target.get_inertia_override for target in targets),
                ((6,) if isinstance(links, str) else (len(targets), 6)),
            ),
        )

    def compile_geom_contact_response(self, geoms: str | tuple[str, ...]) -> ReadRef:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, "geoms")
        targets = tuple(self._get_geom(name) for name in names)
        return self._record_getter(
            "geom_contact_response",
            geoms,
            _GetterRead(
                tuple(target.get_contact_response_override for target in targets),
                ((2,) if isinstance(geoms, str) else (len(targets), 2)),
            ),
        )

    def compile_geom_contact_impedance(self, geoms: str | tuple[str, ...]) -> ReadRef:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, "geoms")
        targets = tuple(self._get_geom(name) for name in names)
        return self._record_getter(
            "geom_contact_impedance",
            geoms,
            _GetterRead(
                tuple(target.get_contact_impedance_override for target in targets),
                ((5,) if isinstance(geoms, str) else (len(targets), 5)),
            ),
        )

    def _actuators(self, names: tuple[str, ...], *, allow_empty: bool = False) -> tuple[mtx.Actuator, ...]:
        names = self._validate_names(names, "actuators", allow_empty=allow_empty)
        targets = []
        for name in names:
            target = self._model.get_actuator(name)
            if target is None:
                raise KeyError(f"Simulator query references unknown actuator {name!r}.")
            targets.append(target)
        return tuple(targets)

    def compile_body_joint_position(self, body: str | tuple[str, ...]) -> ReadRef:
        return self._body_joint_coordinates(body, position=True)

    def compile_body_joint_velocity(self, body: str | tuple[str, ...]) -> ReadRef:
        return self._body_joint_coordinates(body, position=False)

    def _body_joint_coordinates(self, body: str | tuple[str, ...], *, position: bool) -> ReadRef:
        names = self._validate_names((body,) if isinstance(body, str) else body, "bodies")
        targets = tuple(self._get_body(name) for name in names)
        widths = tuple(target.num_joint_dof_pos if position else target.num_joint_dof_vel for target in targets)
        if len(set(widths)) != 1:
            quantity = "position" if position else "velocity"
            raise ValueError(
                f"Simulator query: body joint {quantity} requires equal DOF counts to stack tuple targets; "
                f"got {dict(zip(names, widths, strict=True))}."
            )
        source_type = mtx.query.BodyDofPosition if position else mtx.query.BodyDofVelocity
        if isinstance(body, str):
            return self._record_native(source_type(body, include_base=False), (body, False))
        sources = tuple(self._record_native(source_type(name, include_base=False), (name, False)) for name in names)
        ref = self._body_refs.get(sources)
        if ref is None:
            ref = self._new_ref()
            self._body_refs[sources] = ref
            self._body_collections[ref] = sources
        return ref

    def compile_joints_position(self, joints: tuple[str, ...]) -> ReadRef:
        joints = self._one_dof_joints(joints, position=True)
        return self._record_native(
            mtx.query.JointPosition(tuple(joint.name for joint in joints)), tuple(joint.name for joint in joints)
        )

    def compile_joints_velocity(self, joints: tuple[str, ...]) -> ReadRef:
        joints = self._one_dof_joints(joints, position=False)
        return self._record_native(
            mtx.query.JointVelocity(tuple(joint.name for joint in joints)), tuple(joint.name for joint in joints)
        )

    def compile_links_position(self, links: str | tuple[str, ...]) -> ReadRef:
        if isinstance(links, str):
            return self._atomic_link(links, 3, mtx.query.LinkPosition)
        else:
            return self._batch_links(links, 3, mtx.query.LinkPosition)

    def compile_links_quaternion(self, links: str | tuple[str, ...]) -> ReadRef:
        if isinstance(links, str):
            return self._atomic_link(links, 4, mtx.query.LinkRotation)
        else:
            return self._batch_links(links, 4, mtx.query.LinkRotation)

    def compile_links_linear_velocity(self, links: str | tuple[str, ...]) -> ReadRef:
        if isinstance(links, str):
            return self._atomic_link(links, 3, mtx.query.LinkLinearVelocity)
        else:
            return self._batch_links(links, 3, mtx.query.LinkLinearVelocity)

    def compile_links_angular_velocity(self, links: str | tuple[str, ...]) -> ReadRef:
        if isinstance(links, str):
            return self._atomic_link(links, 3, mtx.query.LinkAngularVelocity)
        else:
            return self._batch_links(links, 3, mtx.query.LinkAngularVelocity)

    def compile_links_net_contact_force(self, links: str | tuple[str, ...]) -> ReadRef:
        if isinstance(links, str):
            return self._atomic_link(links, 6, mtx.query.LinkNetContactForces)
        else:
            return self._batch_links(links, 6, mtx.query.LinkNetContactForces)

    def compile_sensor_values(self, sensors: str | tuple[str, ...]) -> ReadRef:
        sensor_names = self._validate_names((sensors,) if isinstance(sensors, str) else sensors, "sensors")
        return self._record_native(mtx.query.SensorValues(sensor_names), sensor_names)

    def compile_raycast_camera_image(self, sensor: str, field: str) -> ReadRef:
        self._validate_name(sensor)
        camera = self._cameras.get(sensor)
        if camera is None:
            raise KeyError(f"Query requires a compiled raycast camera sensor named {sensor!r}.")
        if field not in ("depth", "distance", "point", "normal"):
            raise ValueError(f"Query requests unknown camera output {field!r}.")
        outputs = (
            ("depth", camera.returns.depth, 1),
            ("distance", camera.returns.distance, 1),
            ("point", camera.returns.point, 3),
            ("normal", camera.returns.normal, 3),
        )
        offset = 0
        field_offset = 0
        channels = 0
        for output, enabled, width in outputs:
            if not enabled:
                continue
            if output == field:
                field_offset, channels = offset, width
            offset += width
        if not channels:
            raise ValueError(f"Camera {sensor!r} does not enable output {field!r}.")
        identity = (sensor, field)
        ref = self._camera_refs.get(identity)
        if ref is None:
            source = self._record_native(mtx.query.SensorValues((sensor,)), (sensor,), view_kind="camera")
            ref = self._new_ref()
            self._camera_refs[identity] = ref
            self._image_views[ref] = (source, camera.height, camera.width, offset, field_offset, channels)
        return ref

    def compile_dof_position(self) -> ReadRef:
        return self._record_native(mtx.query.DofPosition(), ())

    def compile_dof_velocity(self) -> ReadRef:
        return self._record_native(mtx.query.DofVelocity(), ())

    def compile_actuator_ctrl(self, actuators: tuple[str, ...] | None = None) -> ReadRef:
        if actuators is None:
            return self._record_native(mtx.query.ActuatorControls(), ())
        else:
            targets = self._actuators(actuators, allow_empty=True)
            return self._record_native(
                mtx.query.ActuatorControls(tuple(target.name for target in targets)),
                tuple(target.name for target in targets),
            )

    def compile_geom_position(self, geoms: str | tuple[str, ...]) -> ReadRef:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, "geoms")
        indices = tuple(self._get_geom(name).index for name in names)
        return self._record_native(
            mtx.query.GeomPosition(indices), indices, ((3,) if isinstance(geoms, str) else (len(indices), 3))
        )

    def compile_geom_quaternion(self, geoms: str | tuple[str, ...]) -> ReadRef:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, "geoms")
        indices = tuple(self._get_geom(name).index for name in names)
        return self._record_native(
            mtx.query.GeomRotation(indices), indices, ((4,) if isinstance(geoms, str) else (len(indices), 4))
        )

    def compile_geom_linear_velocity(self, geoms: str | tuple[str, ...]) -> ReadRef:
        names = self._validate_names((geoms,) if isinstance(geoms, str) else geoms, "geoms")
        indices = tuple(self._get_geom(name).index for name in names)
        return self._record_native(
            mtx.query.GeomLinearVelocity(indices), indices, ((3,) if isinstance(geoms, str) else (len(indices), 3))
        )

    def compile_site_position(self, sites: tuple[str, ...]) -> ReadRef:
        names = self._validate_names(sites, "sites")
        targets = tuple(self._get_site(name).name for name in names)
        return self._record_native(mtx.query.SitePosition(targets), targets, (len(targets), 3))

    def compile_site_quaternion(self, sites: tuple[str, ...]) -> ReadRef:
        names = self._validate_names(sites, "sites")
        targets = tuple(self._get_site(name).name for name in names)
        return self._record_native(mtx.query.SiteRotation(targets), targets, (len(targets), 4))

    def compile_geom_pair_colliding(self, pairs: tuple[tuple[str, str], ...]) -> ReadRef:
        pairs = self._validate_name_pairs(pairs)
        indices = tuple((self._get_geom(first).index, self._get_geom(second).index) for first, second in pairs)
        return self._record_native(mtx.query.GeomPairCollision(indices), indices, (len(pairs),))

    def _atomic_link(
        self,
        name: str,
        width: int,
        source_type: type[mtx.query.QuerySource],
    ) -> ReadRef:
        index = self._get_link_index(self._validate_name(name))
        return self._record_native(source_type((index,)), (index,), (width,))

    def _batch_links(
        self,
        names: tuple[str, ...],
        width: int,
        source_type: type[mtx.query.QuerySource],
    ) -> ReadRef:
        indices = self._link_indices(names)
        return self._record_native(source_type(indices), indices, (len(indices), width))

    def _link_indices(self, names: tuple[str, ...]) -> tuple[int, ...]:
        link_names = self._validate_names(names, "links")
        return tuple(self._get_link_index(name) for name in link_names)

    @staticmethod
    def _validate_name(name: str) -> str:
        if not isinstance(name, str) or not name:
            raise ValueError("Simulator query names must be non-empty strings.")
        return name

    @classmethod
    def _validate_names(
        cls,
        names: tuple[str, ...],
        kind: str,
        *,
        allow_empty: bool = False,
    ) -> tuple[str, ...]:
        if not isinstance(names, tuple):
            raise TypeError(f"Simulator query {kind} must be tuple[str, ...].")
        if not names and not allow_empty:
            raise ValueError(f"Simulator query must contain at least one {kind} entry.")
        for name in names:
            cls._validate_name(name)
        if len(set(names)) != len(names):
            raise ValueError(f"Simulator query contains duplicate {kind}: {names}.")
        return names

    @staticmethod
    def _validate_name_pairs(pairs: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
        if not isinstance(pairs, tuple):
            raise TypeError("Simulator query geom pairs must be tuple[tuple[str, str], ...].")
        if not pairs:
            raise ValueError("Simulator query must contain at least one geom pair entry.")
        for pair in pairs:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError("Simulator query geom pairs must contain two-name tuples.")
            if any(not isinstance(name, str) or not name for name in pair):
                raise TypeError("Simulator query geom pairs must contain non-empty string names.")
        if len(set(pairs)) != len(pairs):
            raise ValueError(f"Simulator query contains duplicate geom pairs: {pairs}.")
        return pairs

    def _one_dof_joints(self, names: tuple[str, ...], *, position: bool) -> tuple[mtx.Joint, ...]:
        joint_names = self._validate_names(names, "joints")
        joints = []
        for name in joint_names:
            joint = self._model.get_joint(name)
            if joint is None:
                raise KeyError(f"Simulator query references unknown joint {name!r}.")
            width = joint.num_dof_pos if position else joint.num_dof_vel
            if width != 1:
                quantity = "position" if position else "velocity"
                raise ValueError(
                    f"Simulator query joint {name!r} has {width} {quantity} DOFs; exactly one is required."
                )
            joints.append(joint)
        return tuple(joints)

    def _get_joint(self, name: str) -> mtx.Joint:
        joint = self._model.get_joint(name)
        if joint is None:
            raise KeyError(f"Simulator query references unknown joint {name!r}.")
        return joint

    def _get_link(self, name: str) -> mtx.Link:
        return self._model.links[self._get_link_index(name)]

    def _get_body(self, name: str) -> mtx.Body:
        body = self._model.get_body(name)
        if body is None:
            raise KeyError(f"Simulator query references unknown body {name!r}.")
        return body

    def _get_site(self, name: str) -> mtx.Site:
        site = self._model.get_site(name)
        if site is None:
            raise KeyError(f"Simulator query references unknown site {name!r}.")
        return site

    def _get_geom(self, name: str) -> mtx.Geom:
        geom = self._model.get_geom(name)
        if geom is None:
            raise KeyError(f"Simulator query references unknown geom {name!r}.")
        return geom

    def _get_link_index(self, name: str) -> int:
        link = self._model.get_link(name)
        if link is None:
            raise KeyError(f"Simulator query references unknown link {name!r}.")
        return link.index


@dataclass(frozen=True)
class _BatchQueryRead:
    """One native program, with native field IDs mapped back to anonymous reads."""

    program: mtx.query.QueryProgram
    fields: Mapping[str, _NativeRead]
    refs: Mapping[str, ReadRef]


class _MotrixSimReadProgram(ReadProgram):
    """Execute native QuerySources and public batched getters for one scene.

    Native fields alias the QueryProgram buffer; getter outputs are copied into
    a separate stable arena. Each execution reads the requested rows directly;
    cache coordination belongs to core, not either backend read mechanism.
    """

    def __init__(
        self,
        native: _BatchQueryRead,
        source: mtx.SceneData,
        declared: Mapping[str, SimDataQuery],
        bindings: Mapping[str, ReadRef],
        image_views: Mapping[ReadRef, tuple[ReadRef, int, int, int, int, int]],
        getter_reads: Mapping[ReadRef, _GetterRead],
        body_collections: Mapping[ReadRef, tuple[ReadRef, ...]],
    ) -> None:
        self._native = native
        self._source = source
        self._declared = dict(declared)
        num_envs = int(source.shape[0])
        arena = native.program.buffer.reshape(-1)
        row_width = native.program.buffer.shape[-1]
        self._native_views: dict[ReadRef, FloatArray] = {}
        for field in native.program.fields:
            read = native.fields[field.name]
            shape = read.trailing_shape
            if shape is None:
                shape = tuple(field.shape)
            self._native_views[native.refs[field.name]] = _arena_view(
                arena,
                num_envs,
                row_width,
                field.offset,
                shape,
            )
        self._getter_reads = getter_reads
        self._getter_arena = torch.zeros(
            (num_envs, sum(int(np.prod(read.trailing_shape)) for read in getter_reads.values())), dtype=torch.float32
        )
        getter_views: dict[ReadRef, torch.Tensor] = {}
        offset = 0
        for ref, read in getter_reads.items():
            width = int(np.prod(read.trailing_shape))
            getter_views[ref] = self._getter_arena[:, offset : offset + width].view(num_envs, *read.trailing_shape)
            offset += width
        # Camera fields alias a single native pixel-major sensor read. Slice
        # before squeezing so vector/scalar views retain the native row stride.
        for ref, (source_ref, height, width, stride, offset, channels) in image_views.items():
            pixels = self._native_views[source_ref].reshape(num_envs, height, width, stride)
            view = pixels[..., offset : offset + channels]
            self._native_views[ref] = view[..., 0] if channels == 1 else view
        for ref, view in self._native_views.items():
            if view.dtype != np.float32:
                raise RuntimeError(f"Program view for read reference {ref!r} must be float32, got {view.dtype}.")
            if view.shape[0] != num_envs:
                raise RuntimeError(
                    f"Program view for read reference {ref!r} must have leading dimension {num_envs}, got {view.shape}."
                )
        # Public views are torch tensors aliasing the same arena storage; the
        # numpy arena stays private to the backend bridge. Aliased keys
        # (duplicate declarations) share one tensor object. Torch has no
        # read-only tensor flag and ``from_numpy`` drops the numpy
        # non-writeable mark (with a warning), so the read-only contract
        # lives on ``view``; only the read program may write the arena.
        ref_tensors: dict[ReadRef, torch.Tensor] = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            for ref, view in self._native_views.items():
                ref_tensors[ref] = torch.from_numpy(view)
        ref_tensors.update(getter_views)
        # MotrixSim exposes body coordinates only as single-body native sources.
        # Copy those sources into one stable collection arena, never borrowed
        # simulator state; collection layout stays (rows, bodies, coordinates).
        self._body_collections = {
            ref: tuple(ref_tensors[source_ref] for source_ref in sources) for ref, sources in body_collections.items()
        }
        self._body_arena = torch.zeros(
            (num_envs, sum(len(sources) * sources[0].shape[-1] for sources in self._body_collections.values())),
            dtype=torch.float32,
        )
        offset = 0
        for ref, sources in self._body_collections.items():
            width = len(sources) * sources[0].shape[-1]
            ref_tensors[ref] = self._body_arena[:, offset : offset + width].view(
                num_envs, len(sources), sources[0].shape[-1]
            )
            offset += width
        self._ref_tensors = ref_tensors
        self._tensors = {key: ref_tensors[ref] for key, ref in bindings.items()}

    @property
    def arena_bytes(self) -> int:
        return int(
            self._native.program.buffer.nbytes
            + self._getter_arena.numel() * self._getter_arena.element_size()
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
            self._native.program.execute(self._source, env_ids=ids)
            rows = slice(None) if ids is None else torch.from_numpy(ids)
            for ref, sources in self._body_collections.items():
                for column, values in enumerate(sources):
                    self._ref_tensors[ref][rows, column] = values[rows]
            if self._getter_reads and (ids is None or ids.size):
                # Preserve mask order and deduplication without scanning every
                # world for each getter when only a few rows reset.
                selected = None if ids is None else np.unique(ids)
                source = self._source if selected is None else self._source.get(mtx.DisjointIndices(selected))
                for ref, read in self._getter_reads.items():
                    read.read_into(source, self._ref_tensors[ref], selected)


def compile_read_program(
    model: mtx.SceneModel,
    source: mtx.SceneData,
    queries: Mapping[str, SimDataQuery],
    *,
    entity_map: SceneEntityMap,
) -> ReadProgram:
    """Compile native and getter reads; cache coordination belongs to core."""
    compiler = _MotrixSimDataQueryCompiler(model, source, entity_map)
    return compiler.compile(queries)
