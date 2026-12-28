# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Resolve declarative writes against the host model and bind a Warp program."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import motrixsim as mtx
import numpy as np
import torch
import warp as wp

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.write import SimWriteCompiler, WriteProgram
from motrix_env_motrixsim_common.model import geom_size_dimensions, named_body, named_geom, named_joint

if TYPE_CHECKING:
    from motrixsim import gpu

    from motrix_env_motrixsim_warp.runtime import MotrixSimWarpBackend


class WarpWriteCompiler(SimWriteCompiler):
    """Resolve host targets and bind one device program in declaration order."""

    def __init__(self, backend: MotrixSimWarpBackend) -> None:
        self._backend = backend
        self._model = backend.host_model

    @property
    def entity_map(self) -> SceneEntityMap:
        return self._backend.entity_map

    def _begin_compile(self) -> None:
        self._owners: dict[tuple[str, int | str], str] = {}
        self._refresh_kinematics = False
        self._buffers: dict[str, torch.Tensor] = {}
        self._channels: list[_Channel] = []
        self._friction: list[tuple[gpu.Geom, torch.Tensor]] = []
        self._mocap_fields: dict[str, list[_MocapField]] = {}
        self._empty_columns = wp.empty(0, dtype=wp.int32)

    def _build_program(self, *, reset: bool, reset_overrides: bool, forward_kinematics: bool) -> WriteProgram:
        return _WarpWriteProgram(
            self._backend,
            self._buffers,
            self._channels,
            self._friction,
            self._mocap_fields,
            reset=reset,
            reset_overrides=reset_overrides,
            refresh=forward_kinematics and (reset or self._refresh_kinematics),
        )

    def _claim(self, name: str, channel: str, targets: Iterable[int | str]) -> None:
        for target in targets:
            key = channel, target
            previous = self._owners.get(key)
            if previous is not None:
                if channel == "control":
                    actuator = self._model.actuators[int(target)].name
                    raise ValueError(f"CtrlTargetsWrite {previous!r} and {name!r} both target actuator {actuator!r}.")
                raise ValueError(f"Simulator writes {previous!r} and {name!r} conflict on {channel} {target!r}.")
            self._owners[key] = name

    def _buffer(self, name: str, shape: tuple[int, ...], *, scalar: bool = False) -> torch.Tensor:
        buffer = torch.zeros((self._backend.data.num_worlds, *shape), dtype=torch.float32)
        self._buffers[name] = buffer.squeeze(1) if scalar else buffer
        return buffer

    @staticmethod
    def _indices(columns: list[int] | tuple[int, ...] | np.ndarray) -> wp.array:
        return wp.array(np.asarray(columns, dtype=np.int32))

    def _bind_indexed(
        self,
        name: str,
        channel: str,
        target: torch.Tensor,
        indices: np.ndarray,
        *,
        scalar: bool = False,
        quaternion: bool = False,
        additive: bool = False,
        angular_reference_pos_indices: np.ndarray | None = None,
        refresh_kinematics: bool = False,
    ) -> None:
        self._claim(name, channel, map(int, indices.flat))
        self._refresh_kinematics |= refresh_kinematics
        buffer = self._buffer(name, indices.shape, scalar=scalar)
        flat = indices.ravel()
        if flat.size == 0:
            return
        columns = self._empty_columns
        if np.array_equal(flat, np.arange(flat[0], flat[0] + flat.size)):
            target = target[:, int(flat[0]) : int(flat[-1]) + 1]
        else:
            columns = self._indices(flat)

        if quaternion:
            kernel, width, extra = _write_rotations, flat.size // 4, ()
        elif angular_reference_pos_indices is not None:
            references = self._indices(angular_reference_pos_indices.ravel())
            kernel, width, extra = (
                _write_angular_velocity,
                flat.size // 3,
                (wp.from_torch(self._backend.position), references),
            )
        else:
            kernel, width, extra = _write_scalars, flat.size, (self._empty_columns, additive, False)
        values = buffer.flatten(1)
        copy_all = columns is self._empty_columns and kernel is _write_scalars and not additive
        self._channels.append(_Channel(target, values, columns, kernel, width, extra, copy_all))

    def compile_joint_position(self, name: str, joints: tuple[str, ...]) -> None:
        indices = np.asarray([joint.dof_pos_index for joint in self._one_dof_joints(joints)], dtype=np.int32)
        self._bind_indexed(name, "position", self._backend.position, indices, refresh_kinematics=True)

    def compile_joint_velocity(self, name: str, joints: tuple[str, ...]) -> None:
        indices = np.asarray([joint.dof_vel_index for joint in self._one_dof_joints(joints)], dtype=np.int32)
        self._bind_indexed(name, "velocity", self._backend.velocity, indices)

    def compile_joint_quaternion(self, name: str, joints: tuple[str, ...]) -> None:
        starts = [joint.dof_pos_index for joint in self._ball_joints(name, joints)]
        indices = np.asarray(starts, dtype=np.int32)[:, None] + np.arange(4, dtype=np.int32)
        self._bind_indexed(name, "position", self._backend.position, indices, quaternion=True, refresh_kinematics=True)

    def compile_joint_angular_velocity(self, name: str, joints: tuple[str, ...]) -> None:
        starts = [joint.dof_vel_index for joint in self._ball_joints(name, joints)]
        indices = np.asarray(starts, dtype=np.int32)[:, None] + np.arange(3, dtype=np.int32)
        self._bind_indexed(name, "velocity", self._backend.velocity, indices)

    def compile_ctrl_targets(self, name: str, actuators: tuple[str, ...] | None) -> None:
        if actuators is None:
            # Native all-actuator selection also covers unnamed actuators.
            indices = np.arange(self._model.num_actuators, dtype=np.int32)
        else:
            if not actuators:
                raise ValueError(f"CtrlTargetsWrite {name!r} actuator names must not be empty.")
            indices = np.asarray([self._model.get_actuator(actuator).index for actuator in actuators], dtype=np.int32)
        self._bind_indexed(name, "control", self._backend.control, indices)

    def compile_body_position(self, name: str, bodies: str | tuple[str, ...]) -> None:
        bases = self._floating_bases(name, bodies, "BodyPositionWrite")
        indices = np.asarray([base.dof_pos_indices[:3] for base in bases], dtype=np.int32)
        self._bind_indexed(
            name, "position", self._backend.position, indices, scalar=isinstance(bodies, str), refresh_kinematics=True
        )

    def compile_body_rotation(self, name: str, bodies: str | tuple[str, ...]) -> None:
        bases = self._floating_bases(name, bodies, "BodyRotationWrite")
        indices = np.asarray([base.dof_pos_indices[3:] for base in bases], dtype=np.int32)
        self._bind_indexed(
            name,
            "position",
            self._backend.position,
            indices,
            scalar=isinstance(bodies, str),
            quaternion=True,
            refresh_kinematics=True,
        )

    def compile_body_linear_velocity(self, name: str, bodies: str | tuple[str, ...]) -> None:
        bases = self._floating_bases(name, bodies, "BodyLinearVelocityWrite")
        indices = np.asarray([base.dof_vel_indices[:3] for base in bases], dtype=np.int32)
        self._bind_indexed(name, "velocity", self._backend.velocity, indices, scalar=isinstance(bodies, str))

    def compile_body_angular_velocity(self, name: str, bodies: str | tuple[str, ...]) -> None:
        bases = self._floating_bases(name, bodies, "BodyAngularVelocityWrite")
        indices = np.asarray([base.dof_vel_indices[3:] for base in bases], dtype=np.int32)
        self._bind_indexed(
            name,
            "velocity",
            self._backend.velocity,
            indices,
            scalar=isinstance(bodies, str),
            angular_reference_pos_indices=np.asarray([base.dof_pos_indices[3:] for base in bases], dtype=np.int32),
        )

    def compile_add_body_linear_velocity(self, name: str, bodies: str | tuple[str, ...]) -> None:
        bases = self._floating_bases(name, bodies, "AddBodyLinearVelocityWrite")
        indices = np.asarray([base.dof_vel_indices[:3] for base in bases], dtype=np.int32)
        self._bind_indexed(
            name, "velocity", self._backend.velocity, indices, scalar=isinstance(bodies, str), additive=True
        )

    def compile_kinematic_body_position(self, name: str, bodies: str | tuple[str, ...]) -> None:
        self._bind_mocap(name, bodies, "kinematic_position", slice(0, 3))

    def compile_kinematic_body_rotation(self, name: str, bodies: str | tuple[str, ...]) -> None:
        self._bind_mocap(name, bodies, "kinematic_rotation", slice(3, 7))

    def _bind_mocap(self, name: str, bodies: str | tuple[str, ...], channel: str, components: slice) -> None:
        targets = self._mocaps(name, bodies)
        self._claim(name, channel, targets)
        self._refresh_kinematics = True
        buffer = self._buffer(name, (len(targets), components.stop - components.start), scalar=isinstance(bodies, str))
        for column, body in enumerate(targets):
            self._mocap_fields.setdefault(body, []).append(_MocapField(wp.from_torch(buffer[:, column]), components))

    def compile_actuator_kp(self, name: str, actuators: tuple[str, ...]) -> None:
        self._bind_actuator_parameter(name, "actuator_kp", actuators, self._backend.actuator_kp)

    def compile_actuator_damping(self, name: str, actuators: tuple[str, ...]) -> None:
        self._bind_actuator_parameter(name, "actuator_damping", actuators, self._backend.actuator_damping)

    def _bind_actuator_parameter(
        self, name: str, channel: str, actuators: tuple[str, ...], target: torch.Tensor
    ) -> None:
        self._claim(name, channel, actuators)
        columns = self._backend.actuator_columns(actuators)
        self._bind_scalar_parameter(name, target, len(actuators), columns, self._empty_columns)

    def _bind_scalar_parameter(
        self, name: str, target: torch.Tensor, count: int, columns: list[int] | tuple[int, ...], source: wp.array
    ) -> None:
        values = self._buffer(name, (count,))
        extra = (source, False, True)
        self._channels.append(
            _Channel(target.flatten(1), values, self._indices(columns), _write_scalars, len(columns), extra)
        )

    def compile_link_external_wrench(self, name: str, links: str | tuple[str, ...]) -> None:
        targets = (links,) if isinstance(links, str) else links
        self._claim(name, "external_wrench", targets)
        # Validate dynamic links with the same model-bound rules as the CPU backend.
        self._model.compile_write({name: mtx.write.LinkExternalWrench(list(targets))})
        columns = [self._backend.model.get_link_index(link) for link in targets]
        if self._backend.link_wrenches is None:
            self._backend.link_wrenches = wp.to_torch(self._backend.data.link_wrenches)
        values = self._buffer(name, (len(targets), 6), scalar=isinstance(links, str))
        self._channels.append(
            _Channel(
                self._backend.link_wrenches.flatten(1),
                values.flatten(1),
                self._indices(columns),
                _write_vectors,
                len(columns),
                (),
            )
        )

    def compile_link_mass(self, name: str, links: str | tuple[str, ...]) -> None:
        raise NotImplementedError(f"MotrixSim Warp backend write {name!r} does not support LinkMassWrite.")

    def compile_link_com(self, name: str, links: str | tuple[str, ...]) -> None:
        raise NotImplementedError(f"MotrixSim Warp backend write {name!r} does not support LinkComWrite.")

    def compile_gravity(self, name: str) -> None:
        self._claim(name, "gravity", (0,))
        self._channels.append(
            _Channel(self._backend.gravity, self._buffer(name, (3,)), self._empty_columns, _write_vectors, 1, ())
        )

    def compile_geom_friction(self, name: str, geoms: str | tuple[str, ...]) -> None:
        targets = (geoms,) if isinstance(geoms, str) else geoms
        self._claim(name, "geom_friction", targets)
        values = self._buffer(name, (len(targets), 3), scalar=isinstance(geoms, str))
        for column, target in enumerate(targets):
            self._friction.append((self._backend.bind_friction_write(target), values[:, column]))

    def compile_geom_contact_response(self, name: str, geoms: str | tuple[str, ...]) -> None:
        self._bind_contact(name, geoms, "contact_response", self._backend.contact_response, _write_response)

    def compile_geom_contact_impedance(self, name: str, geoms: str | tuple[str, ...]) -> None:
        self._bind_contact(name, geoms, "contact_impedance", self._backend.contact_impedance, _write_impedance)

    def _bind_contact(
        self, name: str, geoms: str | tuple[str, ...], channel: str, target: torch.Tensor, kernel: wp.Kernel
    ) -> None:
        targets = (geoms,) if isinstance(geoms, str) else geoms
        self._claim(name, channel, targets)
        columns = self._backend.contact_columns(targets)
        values = self._buffer(name, (len(targets), target.size(2)), scalar=isinstance(geoms, str))
        self._channels.append(
            _Channel(target.flatten(1), values.flatten(1), self._indices(columns), kernel, len(columns), ())
        )

    def compile_geom_size(self, name: str, geoms: str | tuple[str, ...]) -> None:
        targets = (geoms,) if isinstance(geoms, str) else geoms
        self._claim(name, "geom_size", targets)
        columns = []
        widths = []
        for geom_name in targets:
            geom = named_geom(self._model, geom_name)
            widths.append(geom_size_dimensions(geom, allow_ellipsoid=False))
            columns.append(self._backend.model.get_geom_index(geom_name))
        values = self._buffer(name, (len(targets), 3), scalar=isinstance(geoms, str))
        self._channels.append(
            _Channel(
                self._backend.geom_size.flatten(1),
                values.flatten(1),
                self._indices(columns),
                _write_geom_sizes,
                len(columns),
                (self._indices(widths),),
            )
        )

    def compile_joint_armature(self, name: str, joints: tuple[str, ...]) -> None:
        self._bind_joint_parameter(name, "joint_armature", joints, self._backend.joint_armature)

    def compile_joint_damping(self, name: str, joints: tuple[str, ...]) -> None:
        self._bind_joint_parameter(name, "joint_damping", joints, self._backend.joint_damping)

    def compile_joint_friction_loss(self, name: str, joints: tuple[str, ...]) -> None:
        self._bind_joint_parameter(name, "joint_friction_loss", joints, self._backend.joint_friction_loss)

    def _bind_joint_parameter(self, name: str, channel: str, joints: tuple[str, ...], target: torch.Tensor) -> None:
        self._claim(name, channel, joints)
        columns = []
        source = []
        for index, joint_name in enumerate(joints):
            joint = named_joint(self._model, joint_name)
            columns.extend(range(joint.dof_vel_index, joint.dof_vel_index + joint.num_dof_vel))
            source.extend([index] * joint.num_dof_vel)
        self._bind_scalar_parameter(name, target, len(joints), columns, self._indices(source))

    def _one_dof_joints(self, names: tuple[str, ...]) -> list[mtx.Joint]:
        joints = [named_joint(self._model, name) for name in names]
        for joint in joints:
            if joint.num_dof_pos != 1 or joint.num_dof_vel != 1:
                raise ValueError(f"Simulator write joint {joint.name!r} must have one position and velocity DOF.")
        return joints

    def _ball_joints(self, name: str, names: tuple[str, ...]) -> list[mtx.Joint]:
        joints = [named_joint(self._model, target) for target in names]
        for joint in joints:
            if joint.num_dof_pos != 4 or joint.num_dof_vel != 3:
                raise ValueError(f"Simulator write joint {joint.name!r} in {name!r} must be a ball joint.")
        return joints

    def _floating_bases(self, name: str, bodies: str | tuple[str, ...], write_type: str) -> list[mtx.FloatingBase]:
        bases = []
        targets = (bodies,) if isinstance(bodies, str) else bodies
        for target in targets:
            base = named_body(self._model, target).floatingbase
            if base is None:
                raise ValueError(f"{write_type} {name!r} body {target!r} has no floating base.")
            bases.append(base)
        return bases

    def _mocaps(self, name: str, bodies: str | tuple[str, ...]) -> tuple[str, ...]:
        targets = (bodies,) if isinstance(bodies, str) else bodies
        for target in targets:
            if named_body(self._model, target).mocap is None:
                raise ValueError(f"Kinematic body write target {target!r} in {name!r} is not a mocap body.")
        return targets


@wp.func
def _world(rows: wp.array(dtype=wp.int64), index: int) -> int:
    if rows.shape[0] == 0:
        return index
    return int(rows[index])


@wp.func
def _column(columns: wp.array(dtype=wp.int32), index: int) -> int:
    if columns.shape[0] == 0:
        return index
    return columns[index]


@wp.kernel
def _write_scalars(
    target: wp.array2d(dtype=wp.float32),
    values: wp.array2d(dtype=wp.float32),
    rows: wp.array(dtype=wp.int64),
    columns: wp.array(dtype=wp.int32),
    expand: wp.array(dtype=wp.int32),
    additive: bool,
    parameter: bool,
):
    index, column = wp.tid()
    row = _world(rows, index)
    value = values[row, _column(expand, column)]
    if not parameter or (wp.isfinite(value) and value >= 0.0):
        destination = _column(columns, column)
        if additive:
            value += target[row, destination]
        target[row, destination] = value


@wp.kernel
def _write_rotations(
    target: wp.array2d(dtype=wp.float32),
    values: wp.array2d(dtype=wp.float32),
    rows: wp.array(dtype=wp.int64),
    columns: wp.array(dtype=wp.int32),
):
    index, group = wp.tid()
    row = _world(rows, index)
    start = 4 * group
    x, y, z, w = values[row, start], values[row, start + 1], values[row, start + 2], values[row, start + 3]
    squared_norm = x * x + y * y + z * z + w * w
    # Invalid staged quaternions leave the previous orientation intact.
    if wp.isfinite(x) and wp.isfinite(y) and wp.isfinite(z) and wp.isfinite(w) and squared_norm >= 1.0e-12:
        norm = wp.sqrt(squared_norm)
        target[row, _column(columns, start)] = x / norm
        target[row, _column(columns, start + 1)] = y / norm
        target[row, _column(columns, start + 2)] = z / norm
        target[row, _column(columns, start + 3)] = w / norm


@wp.kernel
def _write_angular_velocity(
    target: wp.array2d(dtype=wp.float32),
    values: wp.array2d(dtype=wp.float32),
    rows: wp.array(dtype=wp.int64),
    columns: wp.array(dtype=wp.int32),
    position: wp.array2d(dtype=wp.float32),
    references: wp.array(dtype=wp.int32),
):
    index, group = wp.tid()
    row = _world(rows, index)
    offset = 4 * group
    imaginary = wp.vec3(
        position[row, references[offset]],
        position[row, references[offset + 1]],
        position[row, references[offset + 2]],
    )
    real = position[row, references[offset + 3]]
    start = 3 * group
    v = wp.vec3(values[row, start], values[row, start + 1], values[row, start + 2])
    local = v + 2.0 * wp.cross(imaginary, wp.cross(imaginary, v) - real * v)
    target[row, _column(columns, start)] = local[0]
    target[row, _column(columns, start + 1)] = local[1]
    target[row, _column(columns, start + 2)] = local[2]


@wp.kernel
def _write_vectors(
    target: wp.array2d(dtype=wp.float32),
    values: wp.array2d(dtype=wp.float32),
    rows: wp.array(dtype=wp.int64),
    columns: wp.array(dtype=wp.int32),
):
    index, vector = wp.tid()
    row = _world(rows, index)
    width = values.shape[1] // wp.max(columns.shape[0], 1)
    for i in range(width):
        if not wp.isfinite(values[row, vector * width + i]):
            return
    destination = _column(columns, vector) * width
    for i in range(width):
        target[row, destination + i] = values[row, vector * width + i]


@wp.func
def _positive_finite(value: float) -> bool:
    return wp.isfinite(value) and value > 0.0


@wp.kernel
def _write_response(
    target: wp.array2d(dtype=wp.float32),
    values: wp.array2d(dtype=wp.float32),
    rows: wp.array(dtype=wp.int64),
    columns: wp.array(dtype=wp.int32),
):
    index, geom = wp.tid()
    row = _world(rows, index)
    time = values[row, geom * 2]
    ratio = values[row, geom * 2 + 1]
    if not _positive_finite(time) or not _positive_finite(ratio):
        return
    # Match the native setter: a rejected spring conversion must preserve the previous response.
    frequency = 1.0 / (time * ratio)
    stiffness = frequency * frequency
    damping = 2.0 * frequency * ratio
    if not _positive_finite(frequency) or not _positive_finite(stiffness) or not _positive_finite(damping):
        return
    target[row, columns[geom] * 2] = time
    target[row, columns[geom] * 2 + 1] = ratio


@wp.kernel
def _write_impedance(
    target: wp.array2d(dtype=wp.float32),
    values: wp.array2d(dtype=wp.float32),
    rows: wp.array(dtype=wp.int64),
    columns: wp.array(dtype=wp.int32),
):
    index, geom = wp.tid()
    row = _world(rows, index)
    start = geom * 5
    for i in range(5):
        if not wp.isfinite(values[row, start + i]):
            return
    d0 = values[row, start]
    dmax = values[row, start + 1]
    width = values[row, start + 2]
    middle = values[row, start + 3]
    power = values[row, start + 4]
    if d0 < 0.0 or d0 > 1.0 or dmax <= 0.0 or dmax > 1.0 or width <= 0.0:
        return
    if middle <= 0.0 or middle >= 1.0 or power < 1.0:
        return
    for i in range(5):
        target[row, columns[geom] * 5 + i] = values[row, start + i]


@wp.kernel
def _write_geom_sizes(
    target: wp.array2d(dtype=wp.float32),
    values: wp.array2d(dtype=wp.float32),
    rows: wp.array(dtype=wp.int64),
    columns: wp.array(dtype=wp.int32),
    widths: wp.array(dtype=wp.int32),
):
    index, geom = wp.tid()
    row = _world(rows, index)
    size = widths[geom]
    for component in range(size):
        value = values[row, geom * 3 + component]
        if not wp.isfinite(value) or value <= 0.0:
            return
    for component in range(size):
        target[row, columns[geom] * 3 + component] = values[row, geom * 3 + component]


@dataclass
class _Channel:
    target: torch.Tensor
    values: torch.Tensor
    columns: wp.array
    kernel: wp.Kernel
    width: int
    extra: tuple[wp.array | bool, ...]
    copy_all: bool = False
    target_view: wp.array = field(init=False)
    values_view: wp.array = field(init=False)

    def __post_init__(self) -> None:
        self.target_view = wp.from_torch(self.target)
        self.values_view = wp.from_torch(self.values)


@dataclass
class _MocapField:
    values: wp.array
    components: slice


class _WarpWriteProgram(WriteProgram):
    def __init__(
        self,
        backend: MotrixSimWarpBackend,
        buffers: dict[str, torch.Tensor],
        channels: list[_Channel],
        friction: list[tuple[gpu.Geom, torch.Tensor]],
        mocap_fields: dict[str, list[_MocapField]],
        *,
        reset: bool,
        reset_overrides: bool,
        refresh: bool,
    ) -> None:
        self._backend = backend
        self._reset = reset
        self._reset_overrides = reset_overrides
        self._refresh = refresh
        self._buffers = buffers
        self._friction = friction
        self._channels = channels
        self._empty_rows = wp.empty(0, dtype=wp.int64)
        self._mocaps = tuple((backend.model.get_body(body).mocap, fields) for body, fields in mocap_fields.items())
        if self._mocaps:
            self._empty_columns = wp.empty(0, dtype=wp.int32)
            self._mocap_mask = torch.empty(backend.data.num_worlds, dtype=torch.bool)
            self._warp_mocap_mask = wp.from_torch(self._mocap_mask)
        if self._channels or self._mocaps:
            wp.load_module(device=backend._warp_device)

    def buffer(self, name: str) -> torch.Tensor:
        return self._buffers[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        backend = self._backend
        ids = None if env_ids is None else backend.selected_world_ids(env_ids)
        count = backend.data.num_worlds if ids is None else ids.numel()
        if not count or not (self._reset or self._refresh or self._channels or self._friction or self._mocaps):
            return

        with backend.physics_stream():
            if self._reset:
                if backend.link_wrenches is not None:
                    if ids is None:
                        backend.link_wrenches.zero_()
                    else:
                        backend.link_wrenches.index_fill_(0, ids, 0.0)
                if self._reset_overrides:
                    backend.reset_parameters(ids)
                if ids is None:
                    backend.position.copy_(backend._initial_position)
                    backend.velocity.zero_()
                    backend.control.zero_()
                else:
                    backend.position.index_copy_(0, ids, backend._initial_position.expand(count, -1))
                    backend.velocity.index_fill_(0, ids, 0.0)
                    backend.control.index_fill_(0, ids, 0.0)

            rows = self._empty_rows if ids is None else wp.from_torch(ids)
            for channel in self._channels:
                if ids is None and channel.copy_all:
                    channel.target.copy_(channel.values)
                else:
                    wp.launch(
                        channel.kernel,
                        (count, channel.width),
                        inputs=[channel.target_view, channel.values_view, rows, channel.columns, *channel.extra],
                    )

            for geom, values in self._friction:
                backend.write_friction(geom, values, ids)

            warp_mask = None
            if self._mocaps and ids is not None:
                self._mocap_mask.zero_().index_fill_(0, ids, True)
                warp_mask = self._warp_mocap_mask
            for mocap, fields in self._mocaps:
                # The SDK provides a snapshot of the authoritative pose. Preserve its
                # unstaged components and submit one pose update per body.
                warp_poses = mocap.get_pose(backend.data)
                poses = wp.to_torch(warp_poses)
                for pose_field in fields:
                    rotation = pose_field.components.start == 3
                    target = wp.from_torch(poses[:, pose_field.components])
                    kernel = _write_rotations if rotation else _write_scalars
                    extra = () if rotation else (self._empty_columns, False, False)
                    wp.launch(
                        kernel,
                        (count, 1 if rotation else 3),
                        inputs=[target, pose_field.values, rows, self._empty_columns, *extra],
                    )
                mocap.set_pose(backend.data, warp_poses, world_mask=warp_mask)
            if self._refresh:
                backend.model.forward_kinematic(backend.data)
