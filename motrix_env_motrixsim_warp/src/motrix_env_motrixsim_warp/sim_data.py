# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compile Warp backend reads into persistent device snapshots."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import motrixsim as mtx
import torch
import warp as wp

from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_motrixsim_common.read_targets import HostReadCompiler

if TYPE_CHECKING:
    from motrixsim import gpu

    from motrix_env_motrixsim_warp.runtime import MotrixSimWarpBackend


@dataclass(frozen=True)
class _ReadSource:
    tensor: torch.Tensor
    columns: torch.Tensor | None = None


def _column_slice(indices: Iterable[int]) -> slice | None:
    columns = tuple(int(index) for index in indices)
    if not columns:
        return slice(0, 0)
    first = columns[0]
    if columns == tuple(range(first, first + len(columns))):
        return slice(first, first + len(columns))
    return None


class WarpReadCompiler(HostReadCompiler):
    """Resolve names and bind device storage once for one SceneData instance."""

    def __init__(self, backend: MotrixSimWarpBackend) -> None:
        self.backend = backend
        super().__init__(backend.host_model)

    def _begin_compile(self) -> None:
        self.fields: dict[str, tuple[_ReadSource, ...]] = {}
        self.sensors: dict[str, torch.Tensor] = {}
        self.poses: dict[tuple[str, str], torch.Tensor] = {}
        self.link_poses = None

    def _build_program(self) -> ReadProgram:
        return WarpReadProgram(self)

    def _columns(self, key: str, indices: Iterable[int], target: torch.Tensor) -> None:
        columns_tuple = tuple(int(index) for index in indices)
        span = _column_slice(columns_tuple)
        if span is not None:
            self._view_field(key, target[:, span])
        else:
            columns = torch.tensor(columns_tuple, dtype=torch.long)
            self.fields[key] = (_ReadSource(target, columns),)

    def compile_body_joint_position(self, key: str, body: str) -> None:
        obj = self._get_body(self._validate_name(body, key), key)
        self._columns(key, obj.get_dof_pos_indices(False), self.backend.position)

    def compile_body_joint_velocity(self, key: str, body: str) -> None:
        obj = self._get_body(self._validate_name(body, key), key)
        self._columns(key, obj.get_dof_vel_indices(False), self.backend.velocity)

    def compile_joints_position(self, key: str, joints: tuple[str, ...]) -> None:
        resolved = self._one_dof_joints(key, joints, position=True)
        self._columns(key, [joint.dof_pos_index for joint in resolved], self.backend.position)

    def compile_joints_velocity(self, key: str, joints: tuple[str, ...]) -> None:
        resolved = self._one_dof_joints(key, joints, position=False)
        self._columns(key, [joint.dof_vel_index for joint in resolved], self.backend.velocity)

    def _view_field(self, key: str, view: torch.Tensor) -> None:
        self.fields[key] = (_ReadSource(view),)

    def _link_pose(self, key: str, links: str | tuple[str, ...], components: slice) -> None:
        if self.link_poses is None:
            self.link_poses = wp.to_torch(self.backend.model.get_link_poses(self.backend.data))
        poses = self.link_poses
        if isinstance(links, str):
            index = self._get_link_index(self._validate_name(links, key), key)
            self._view_field(key, poses[:, index, components])
        else:
            indices = self._link_indices(key, links)
            span = _column_slice(indices)
            if span is not None:
                self._view_field(key, poses[:, span, components])
            else:
                index = torch.tensor(indices)
                self.fields[key] = (_ReadSource(poses[:, :, components], index),)

    def compile_links_position(self, key: str, links: str | tuple[str, ...]) -> None:
        self._link_pose(key, links, slice(3))

    def compile_links_quaternion(self, key: str, links: str | tuple[str, ...]) -> None:
        self._link_pose(key, links, slice(3, 7))

    def _link_velocity(
        self, key: str, links: str | tuple[str, ...], method: Callable[[gpu.Link, gpu.SceneData], wp.array]
    ) -> None:
        single = isinstance(links, str)
        names = (links,) if single else links
        self._link_indices(key, names)
        velocities = tuple(wp.to_torch(method(self.backend.model.get_link(name), self.backend.data)) for name in names)
        if single:
            self._view_field(key, velocities[0])
        elif len(velocities) == 1:
            self._view_field(key, velocities[0][:, None, :])
        else:
            self.fields[key] = tuple(_ReadSource(velocity[:, None, :]) for velocity in velocities)

    def compile_links_linear_velocity(self, key: str, links: str | tuple[str, ...]) -> None:
        self._link_velocity(key, links, lambda link, data: link.get_linear_velocity(data))

    def compile_links_angular_velocity(self, key: str, links: str | tuple[str, ...]) -> None:
        self._link_velocity(key, links, lambda link, data: link.get_angular_velocity(data))

    def compile_links_net_contact_force(self, key: str, links: str | tuple[str, ...]) -> None:
        raise NotImplementedError(f"MotrixSim Warp backend query {key!r} cannot read contact forces for {links!r}.")

    def compile_body_link_net_contact_force(self, key: str, body: str, exclude_links: tuple[str, ...]) -> None:
        raise NotImplementedError(f"MotrixSim Warp backend query {key!r} cannot read contact forces for body {body!r}.")

    def compile_sensor_values(self, key: str, sensors: tuple[str, ...]) -> None:
        names = self._validate_names(sensors, key, "sensors")
        for name in names:
            if name in self.sensors:
                continue
            model_sensors = self._model.sensors
            if name not in model_sensors.names:
                raise KeyError(f"Simulator query {key!r} references unknown sensor {name!r}.")
            sensor = model_sensors[model_sensors.names.index(name)]
            if isinstance(sensor, (mtx.ContactSensor, mtx.TouchSensor, mtx.ActuatorSensor, mtx.RaycastCameraSensor)):
                raise NotImplementedError(
                    f"MotrixSim Warp backend query {key!r} cannot read sensor {name!r} ({type(sensor).__name__})."
                )
            self.sensors[name] = wp.to_torch(self.backend.model.get_sensor_value(name, self.backend.data))
        self.fields[key] = tuple(_ReadSource(self.sensors[name]) for name in names)

    def compile_raycast_camera_image(self, key: str, sensor: str, field: str) -> None:
        raise NotImplementedError(f"MotrixSim Warp backend does not support raycast camera {sensor!r}.")

    def _pose(self, key: str, kind: Literal["geom", "site"], name: str, components: slice) -> None:
        token = (kind, name)
        if token not in self.poses:
            if kind == "geom":
                self._get_geom(self._validate_name(name, key), key)
                obj = self.backend.model.get_geom(name)
            else:
                self._get_site(self._validate_name(name, key), key)
                obj = self.backend.model.get_site(name)
            self.poses[token] = wp.to_torch(obj.get_pose(self.backend.data))
        pose = self.poses[token]
        self._view_field(key, pose[:, components])

    def compile_site_position(self, key: str, site: str) -> None:
        self._pose(key, "site", site, slice(3))

    def compile_site_quaternion(self, key: str, site: str) -> None:
        self._pose(key, "site", site, slice(3, 7))

    def compile_geom_position(self, key: str, geom: str) -> None:
        self._pose(key, "geom", geom, slice(3))

    def compile_geom_quaternion(self, key: str, geom: str) -> None:
        self._pose(key, "geom", geom, slice(3, 7))

    def compile_geom_linear_velocity(self, key: str, geom: str) -> None:
        self._get_geom(self._validate_name(geom, key), key)
        obj = self.backend.model.get_geom(geom)
        velocity = wp.to_torch(obj.get_linear_velocity(self.backend.data))
        self._view_field(key, velocity)

    def compile_geom_pair_colliding(self, key: str, pairs: tuple[tuple[str, str], ...]) -> None:
        raise NotImplementedError(
            f"MotrixSim Warp backend query {key!r} needs collisions at a written pose: "
            "the GPU collision table only refreshes on a physics step."
        )

    def _joint_parameter(self, key: str, joints: tuple[str, ...], channel: str) -> None:
        names = self._validate_names(joints, key, "joints")
        columns = [self._get_joint(name, key).dof_vel_index for name in names]
        self._columns(key, columns, self.backend.parameter_array(channel))

    def compile_joint_armature(self, key: str, joints: tuple[str, ...]) -> None:
        self._joint_parameter(key, joints, "joint_armature")

    def compile_joint_damping(self, key: str, joints: tuple[str, ...]) -> None:
        self._joint_parameter(key, joints, "joint_damping")

    def compile_joint_friction_loss(self, key: str, joints: tuple[str, ...]) -> None:
        self._joint_parameter(key, joints, "joint_friction_loss")

    def _actuator_parameter(self, key: str, actuators: tuple[str, ...], channel: str) -> None:
        names = self._validate_names(actuators, key, "actuators")
        self._columns(key, self.backend.actuator_columns(names), self.backend.parameter_array(channel))

    def compile_actuator_kp(self, key: str, actuators: tuple[str, ...]) -> None:
        self._actuator_parameter(key, actuators, "actuator_kp")

    def compile_actuator_damping(self, key: str, actuators: tuple[str, ...]) -> None:
        self._actuator_parameter(key, actuators, "actuator_damping")

    def compile_dof_position(self, key: str) -> None:
        self._view_field(key, self.backend.position)

    def compile_dof_velocity(self, key: str) -> None:
        self._view_field(key, self.backend.velocity)

    def compile_actuator_ctrl(self, key: str) -> None:
        self._view_field(key, self.backend.control)

    def _body_link_indices(self, key: str, body: str, exclude_links: tuple[str, ...]) -> tuple[int, ...]:
        links = self._get_body(self._validate_name(body, key), key).links
        excluded = set(self._validate_names(exclude_links, key, "excluded links", allow_empty=True))
        unknown = sorted(excluded.difference(link.name for link in links))
        if unknown:
            raise KeyError(f"Simulator query {key!r} excludes unknown body links: {unknown}.")
        return tuple(link.index for link in links if link.name not in excluded)


@wp.struct
class _ReadPlane:
    output: wp.array3d(dtype=wp.float32)
    source: wp.array3d(dtype=wp.float32)
    columns: wp.array(dtype=wp.int64)
    offset: int


@wp.kernel
def _read_selected_rows(
    ids: wp.array(dtype=wp.int64),
    planes: wp.array(dtype=_ReadPlane),
    ends: wp.array(dtype=wp.int32),
):
    i, feature = wp.tid()
    plane = planes[wp.lower_bound(ends, feature + 1)]
    offset = feature - plane.offset
    components = plane.output.shape[2]
    j = offset // components
    k = offset % components
    row = int(ids[i])
    column = j if plane.columns.shape[0] == 0 else int(plane.columns[j])
    plane.output[row, j, k] = plane.source[row, column, k]


@dataclass(frozen=True)
class _ReadBinding:
    output: torch.Tensor
    source: _ReadSource


def _row_planes(tensor: torch.Tensor) -> torch.Tensor:
    # Keep per-world strides for link poses.
    if tensor.ndim == 2:
        return tensor.unsqueeze(-1)
    return tensor


class WarpReadProgram(ReadProgram):
    def __init__(self, compiler: WarpReadCompiler) -> None:
        backend = compiler.backend
        self._backend = backend
        self._queries = compiler.queries
        outputs: dict[str, torch.Tensor] = {}
        bindings: list[_ReadBinding] = []
        for key, sources in compiler.fields.items():
            shape = sources[0].tensor.shape
            widths = [source.tensor.size(1) if source.columns is None else source.columns.numel() for source in sources]
            output = torch.empty((shape[0], sum(widths), *shape[2:]), dtype=torch.float32)
            outputs[key] = output
            start = 0
            for source, width in zip(sources, widths, strict=True):
                view = output[:, start : start + width]
                start += width
                if view.numel() != 0:
                    bindings.append(_ReadBinding(view, source))
        self._arena_bytes = sum(out.numel() * out.element_size() for out in outputs.values())
        self._outputs = {key: outputs[canonical] for key, canonical in compiler.aliases.items()}
        self._bindings = tuple(bindings)
        self._graph = None
        self._direct = len(bindings) == 1 and bindings[0].source.columns is None
        if not bindings:
            return
        self._bind_selected_reads()
        if self._direct:
            binding = bindings[0]
            binding.output.copy_(binding.source.tensor)
            return

        def publish() -> None:
            for binding in bindings:
                tensor, columns = binding.source.tensor, binding.source.columns
                binding.output.copy_(tensor if columns is None else tensor[:, columns])

        self._read_all = torch.compile(publish, dynamic=False, options={"triton.cudagraphs": False})
        self._read_all()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=backend._torch_stream):
            self._read_all()

    def _bind_selected_reads(self) -> None:
        # A single launch reads all fields only for the requested worlds. The
        # lookup table partitions each world's flat feature axis by source.
        empty_columns = wp.empty(0, dtype=wp.int64)
        planes = []
        ends = []
        width = 0
        for binding in self._bindings:
            plane = _ReadPlane()
            plane.output = wp.from_torch(_row_planes(binding.output))
            plane.source = wp.from_torch(_row_planes(binding.source.tensor))
            columns = binding.source.columns
            plane.columns = empty_columns if columns is None else wp.from_torch(columns)
            plane.offset = width
            width += plane.output.shape[1] * plane.output.shape[2]
            planes.append(plane)
            ends.append(width)
        # Keep the wrapped source arrays alive for the stored device descriptors.
        self._read_planes = planes
        self._read_width = width
        self._read_count = 1
        self._read_selected = wp.launch(
            _read_selected_rows,
            dim=(1, width),
            inputs=[
                empty_columns,
                wp.array(planes, dtype=_ReadPlane),
                wp.array(ends, dtype=wp.int32),
            ],
            record_cmd=True,
        )

    @property
    def arena_bytes(self) -> int:
        return self._arena_bytes

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self._queries)

    def query(self, key: str) -> SimDataQuery:
        return self._queries[key]

    def view(self, key: str) -> torch.Tensor:
        return self._outputs[key]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        ids = None if env_ids is None else self._backend.selected_world_ids(env_ids, unique=False)
        if not self._bindings:
            return
        if ids is not None and not ids.numel():
            return
        with self._backend.physics_stream():
            if ids is not None:
                count = ids.numel()
                if count != self._read_count:
                    self._read_selected.set_dim((count, self._read_width))
                    self._read_count = count
                self._read_selected.set_param_at_index_from_ctype(0, wp.from_torch(ids, return_ctype=True))
                self._read_selected.launch()
            elif self._direct:
                binding = self._bindings[0]
                binding.output.copy_(binding.source.tensor)
            elif torch.cuda.is_current_stream_capturing():
                self._read_all()
            else:
                self._graph.replay()


def compile_read_program(backend: MotrixSimWarpBackend, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
    """Bind the declared views and allocate a persistent device read program."""
    return WarpReadCompiler(backend).compile(queries)
