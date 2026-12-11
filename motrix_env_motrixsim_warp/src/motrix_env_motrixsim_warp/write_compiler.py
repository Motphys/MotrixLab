# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Resolve declarative writes against the host model and bind a Warp program."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import motrixsim as mtx
import numpy as np
import torch
import warp as wp

from motrix_env_core.sim.write import (
    ActuatorForceRangeWrite,
    GeomContactImpedanceWrite,
    GeomContactResponseWrite,
    GeomFrictionWrite,
    LinkComWrite,
    LinkInertiaWrite,
    LinkMassWrite,
    WriteProgram,
)
from motrix_env_motrixsim_common.model import named_geom, named_joint
from motrix_env_motrixsim_common.write_targets import HostWriteCompiler, ResolvedWrite

if TYPE_CHECKING:
    from motrix_env_motrixsim_warp.runtime import MotrixSimWarpBackend


class WarpWriteCompiler(HostWriteCompiler):
    """Bind validated writes to Warp scene buffers."""

    def __init__(self, backend: MotrixSimWarpBackend) -> None:
        super().__init__(backend.host_model)
        self._backend = backend

    def _bind_program(self, fields: dict[str, ResolvedWrite], *, reset: bool, refresh: bool) -> WriteProgram:
        with self._backend.physics_stream(), self._backend.device:
            return WarpWriteProgram(self._backend, fields, reset, refresh)


def _geom_size_dimensions(shape: mtx.Shape) -> int:
    if shape == mtx.Shape.Sphere:
        return 1
    if shape in (mtx.Shape.Capsule, mtx.Shape.Cylinder):
        return 2
    if shape == mtx.Shape.Cuboid:
        return 3
    return 0


_JOINT_PARAMETERS = ("joint_armature", "joint_damping", "joint_friction_loss")
_UNSUPPORTED_PARAMETERS = {
    "actuator_force_range": ActuatorForceRangeWrite,
    "geom_contact_impedance": GeomContactImpedanceWrite,
    "geom_contact_response": GeomContactResponseWrite,
    "geom_friction": GeomFrictionWrite,
    "link_com": LinkComWrite,
    "link_inertia": LinkInertiaWrite,
    "link_mass": LinkMassWrite,
}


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
    target_view: wp.array
    values_view: wp.array
    columns: wp.array
    kernel: wp.Kernel
    width: int
    extra: tuple[wp.array | bool, ...]
    copy_all: bool = False


@dataclass
class _MocapField:
    values: wp.array
    components: slice


class WarpWriteProgram(WriteProgram):
    def __init__(
        self,
        backend: MotrixSimWarpBackend,
        fields: dict[str, ResolvedWrite],
        reset: bool,
        refresh: bool,
    ) -> None:
        self._backend = backend
        self._reset = reset
        self._refresh = refresh
        self._buffers: dict[str, torch.Tensor] = {}
        self._channels: list[_Channel] = []
        self._parameters: list[_Channel] = []
        self._empty_rows = wp.empty(0, dtype=wp.int64)
        self._empty_columns = wp.empty(0, dtype=wp.int32)
        self._positions = wp.from_torch(backend.position)
        mocap_fields: dict[str, list[_MocapField]] = {}
        for name, field in fields.items():
            if field.channel in ("actuator_kp", "actuator_damping", "geom_size", *_JOINT_PARAMETERS):
                self._bind_parameter(name, field)
            elif field.channel in ("kinematic_position", "kinematic_rotation"):
                rotation = field.quaternion
                buffer = self._buffer(name, (len(field.targets), 4 if rotation else 3))
                components = slice(3, 7) if rotation else slice(0, 3)
                for column, body in enumerate(field.targets):
                    mocap_fields.setdefault(body, []).append(_MocapField(wp.from_torch(buffer[:, column]), components))
            else:
                self._bind_channel(name, field)
        self._mocaps = tuple((backend.model.get_body(body).mocap, fields) for body, fields in mocap_fields.items())
        if self._mocaps:
            self._mocap_mask = torch.empty(backend.data.num_worlds, dtype=torch.bool)
            self._warp_mocap_mask = wp.from_torch(self._mocap_mask)
        if self._channels or self._parameters or self._mocaps:
            wp.load_module(device=backend._warp_device)

    def _buffer(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        buffer = self._backend.position.new_zeros((self._backend.data.num_worlds, *shape))
        self._buffers[name] = buffer
        return buffer

    def _indices(self, columns: list[int] | np.ndarray) -> wp.array:
        return wp.array(np.asarray(columns, dtype=np.int32))

    def _bind_channel(self, name: str, field: ResolvedWrite) -> None:
        backend = self._backend
        for indices, target in (
            (field.ctrl_indices, backend.control),
            (field.pos_indices, backend.position),
            (field.vel_indices, backend.velocity),
        ):
            if indices is not None:
                break
        else:
            write_type = _UNSUPPORTED_PARAMETERS[field.channel]
            raise NotImplementedError(f"MotrixSim Warp backend write {name!r} does not support {write_type.__name__}.")

        buffer = self._buffer(name, indices.shape)
        flat = indices.ravel()
        if flat.size == 0:
            return
        columns = self._empty_columns
        if np.array_equal(flat, np.arange(flat[0], flat[0] + flat.size)):
            target = target[:, int(flat[0]) : int(flat[-1]) + 1]
        else:
            columns = self._indices(flat)

        if field.quaternion:
            kernel, width, extra = _write_rotations, flat.size // 4, ()
        elif field.angular_reference_pos_indices is not None:
            references = self._indices(field.angular_reference_pos_indices.ravel())
            kernel, width, extra = _write_angular_velocity, flat.size // 3, (self._positions, references)
        else:
            kernel, width, extra = _write_scalars, flat.size, (self._empty_columns, field.additive, False)
        values = buffer.flatten(1)
        copy_all = columns is self._empty_columns and kernel is _write_scalars and not field.additive
        self._channels.append(
            _Channel(
                target, values, wp.from_torch(target), wp.from_torch(values), columns, kernel, width, extra, copy_all
            )
        )

    def _bind_parameter(self, name: str, field: ResolvedWrite) -> None:
        backend = self._backend
        target = backend.parameter_array(field.channel)
        shape = (len(field.targets),)
        kernel = _write_scalars
        expand = self._empty_columns
        if field.channel in _JOINT_PARAMETERS:
            columns = []
            source = []
            for index, joint_name in enumerate(field.targets):
                joint = named_joint(backend.host_model, joint_name)
                columns.extend(range(joint.dof_vel_index, joint.dof_vel_index + joint.num_dof_vel))
                source.extend([index] * joint.num_dof_vel)
            expand = self._indices(source)
        elif field.channel == "geom_size":
            columns = [backend.model.get_geom_index(geom_name) for geom_name in field.targets]
            widths = []
            for geom_name in field.targets:
                geom = named_geom(backend.host_model, geom_name)
                if geom.shape == mtx.Shape.Ellipsoid:
                    raise NotImplementedError(f"Warp geom size override does not support ellipsoid {geom_name!r}.")
                widths.append(_geom_size_dimensions(geom.shape))
            shape += (3,)
            kernel = _write_geom_sizes
            extra = (self._indices(widths),)
        else:
            columns = backend.actuator_columns(field.targets)
        if kernel is _write_scalars:
            extra = (expand, False, True)
        target = target.flatten(1)
        values = self._buffer(name, shape).flatten(1)
        self._parameters.append(
            _Channel(
                target,
                values,
                wp.from_torch(target),
                wp.from_torch(values),
                self._indices(list(columns)),
                kernel,
                len(columns),
                extra,
            )
        )

    def buffer(self, name: str) -> torch.Tensor:
        return self._buffers[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        backend = self._backend
        ids = None if env_ids is None else backend.selected_world_ids(env_ids)
        count = backend.data.num_worlds if ids is None else ids.numel()
        if not count or not (self._reset or self._refresh or self._channels or self._parameters or self._mocaps):
            return

        with backend.physics_stream():
            if self._reset:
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
                    self._launch(channel, rows, count)
            for parameter in self._parameters:
                self._launch(parameter, rows, count)

            warp_mask = None
            if self._mocaps and ids is not None:
                self._mocap_mask.zero_().index_fill_(0, ids, True)
                warp_mask = self._warp_mocap_mask
            for mocap, fields in self._mocaps:
                # The SDK provides a snapshot of the authoritative pose. Preserve its
                # unstaged components and submit one pose update per body.
                warp_poses = mocap.get_pose(backend.data)
                poses = wp.to_torch(warp_poses)
                for field in fields:
                    rotation = field.components.start == 3
                    target = wp.from_torch(poses[:, field.components])
                    kernel = _write_rotations if rotation else _write_scalars
                    extra = () if rotation else (self._empty_columns, False, False)
                    wp.launch(
                        kernel,
                        (count, 1 if rotation else 3),
                        inputs=[target, field.values, rows, self._empty_columns, *extra],
                    )
                mocap.set_pose(backend.data, warp_poses, world_mask=warp_mask)
            backend.refresh_writes(ids, reset=self._reset, refresh=self._refresh)

    @staticmethod
    def _launch(channel: _Channel, rows: wp.array, count: int) -> None:
        wp.launch(
            channel.kernel,
            (count, channel.width),
            inputs=[channel.target_view, channel.values_view, rows, channel.columns, *channel.extra],
        )
