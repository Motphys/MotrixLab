# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compile Warp backend reads into persistent device snapshots."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import warp as wp
from torch.utils._triton import has_triton

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.read import ReadProgram, ReadRef, SimDataQuery, SimDataQueryCompiler
from motrix_env_motrixsim_common.model import geom_size_dimensions, named_body, named_geom, named_joint, named_link

if TYPE_CHECKING:
    from motrixsim import gpu

    from motrix_env_motrixsim_warp.runtime import MotrixSimWarpBackend


@dataclass(frozen=True)
class _ReadSource:
    tensor: torch.Tensor
    columns: torch.Tensor | None = None


def _query_name(name: str) -> str:
    # The SDK also accepts integer indices, but selectors declare engine names.
    if not isinstance(name, str) or not name:
        raise ValueError("Simulator query names must be non-empty strings.")
    return name


class WarpReadCompiler(SimDataQueryCompiler):
    """Resolve names and bind device storage once for one SceneData instance."""

    def __init__(self, backend: MotrixSimWarpBackend) -> None:
        self.backend = backend
        self._model = backend.host_model

    def _begin_compile(self) -> None:
        self.body_shapes: dict[ReadRef, tuple[int, int]] = {}
        self.fields: dict[ReadRef, tuple[_ReadSource, ...]] = {}
        self.geom_snapshots: dict[tuple[str, str], tuple[Callable[[gpu.SceneData], wp.array], torch.Tensor]] = {}
        self.sensors: dict[str, torch.Tensor] = {}
        self.poses: dict[tuple[str, str], torch.Tensor] = {}
        self.link_poses = None

    @property
    def entity_map(self) -> SceneEntityMap:
        return self.backend.entity_map

    def _build_program(self, queries: Mapping[str, SimDataQuery], bindings: Mapping[str, ReadRef]) -> ReadProgram:
        return _WarpReadProgram(self, queries, bindings)

    def _view_field(self, view: torch.Tensor) -> ReadRef:
        key = ReadRef(len(self.fields))
        self.fields[key] = (_ReadSource(view),)
        return key

    def _columns(self, indices: Iterable[int], target: torch.Tensor) -> ReadRef:
        columns = tuple(int(index) for index in indices)
        first = columns[0] if columns else 0
        if columns == tuple(range(first, first + len(columns))):
            return self._view_field(target[:, first : first + len(columns)])
        key = ReadRef(len(self.fields))
        self.fields[key] = (_ReadSource(target, torch.tensor(columns, dtype=torch.long)),)
        return key

    def _body_coordinates(self, body: str | tuple[str, ...], *, position: bool) -> ReadRef:
        names = (body,) if isinstance(body, str) else body
        bodies = [named_body(self._model, name) for name in names]
        columns = [obj.get_dof_pos_indices(False) if position else obj.get_dof_vel_indices(False) for obj in bodies]
        width = len(columns[0])
        if any(len(row) != width for row in columns):
            raise ValueError("Body joint coordinates require equal DOF counts to stack tuple targets.")
        target = self.backend.position if position else self.backend.velocity
        key = self._columns((index for row in columns for index in row), target)
        if isinstance(body, tuple):
            self.body_shapes[key] = (len(names), width)
        return key

    def compile_body_joint_position(self, body: str | tuple[str, ...]) -> ReadRef:
        return self._body_coordinates(body, position=True)

    def compile_body_joint_velocity(self, body: str | tuple[str, ...]) -> ReadRef:
        return self._body_coordinates(body, position=False)

    def _joint_coordinates(self, joints: tuple[str, ...], *, position: bool) -> ReadRef:
        columns = []
        for name in joints:
            joint = named_joint(self._model, _query_name(name))
            width = joint.num_dof_pos if position else joint.num_dof_vel
            if width != 1:
                quantity = "position" if position else "velocity"
                raise ValueError(f"Joint {name!r} has {width} {quantity} DOFs; exactly one is required.")
            columns.append(joint.dof_pos_index if position else joint.dof_vel_index)
        return self._columns(columns, self.backend.position if position else self.backend.velocity)

    def compile_joints_position(self, joints: tuple[str, ...]) -> ReadRef:
        return self._joint_coordinates(joints, position=True)

    def compile_joints_velocity(self, joints: tuple[str, ...]) -> ReadRef:
        return self._joint_coordinates(joints, position=False)

    def _link_pose(self, links: str | tuple[str, ...], components: slice) -> ReadRef:
        if self.link_poses is None:
            self.link_poses = wp.to_torch(self.backend.model.get_link_poses(self.backend.data))
        poses = self.link_poses[:, :, components]
        if isinstance(links, str):
            return self._view_field(poses[:, named_link(self._model, _query_name(links)).index])
        return self._columns((named_link(self._model, _query_name(name)).index for name in links), poses)

    def compile_links_position(self, links: str | tuple[str, ...]) -> ReadRef:
        return self._link_pose(links, slice(3))

    def compile_links_quaternion(self, links: str | tuple[str, ...]) -> ReadRef:
        return self._link_pose(links, slice(3, 7))

    def _link_velocity(
        self, links: str | tuple[str, ...], method: Callable[[gpu.Link, gpu.SceneData], wp.array]
    ) -> ReadRef:
        def velocity(name: str) -> torch.Tensor:
            link = self.backend.model.get_link(_query_name(name))
            if link is None:
                raise KeyError(f"Unknown link {name!r}.")
            return wp.to_torch(method(link, self.backend.data))

        return self._object_read(links, velocity)

    def compile_links_linear_velocity(self, links: str | tuple[str, ...]) -> ReadRef:
        return self._link_velocity(links, lambda link, data: link.get_linear_velocity(data))

    def compile_links_angular_velocity(self, links: str | tuple[str, ...]) -> ReadRef:
        return self._link_velocity(links, lambda link, data: link.get_angular_velocity(data))

    def compile_links_net_contact_force(self, links: str | tuple[str, ...]) -> ReadRef:
        raise NotImplementedError(f"MotrixSim Warp cannot read contact forces for {links!r}.")

    def compile_sensor_values(self, sensors: str | tuple[str, ...]) -> ReadRef:
        key = ReadRef(len(self.fields))
        names = (sensors,) if isinstance(sensors, str) else sensors
        for name in names:
            if name in self.sensors:
                continue
            try:
                value = self.backend.model.get_sensor_value(name, self.backend.data)
            except RuntimeError as error:
                # The GPU model can omit sensors declared in the host scene.
                if str(error) != f"sensor '{name}' not found":
                    raise
                if name not in self._model.sensors.names:
                    raise KeyError(f"Unknown sensor {name!r}.") from error
                sensor = self._model.sensors[name]
                raise NotImplementedError(
                    f"MotrixSim Warp cannot read sensor {name!r} ({type(sensor).__name__})."
                ) from error
            self.sensors[name] = wp.to_torch(value)
        self.fields[key] = tuple(_ReadSource(self.sensors[name]) for name in names)
        return key

    def compile_raycast_camera_image(self, sensor: str, field: str) -> ReadRef:
        raise NotImplementedError(f"MotrixSim Warp backend does not support raycast camera {sensor!r}.")

    def _pose(self, kind: Literal["geom", "site"], name: str) -> torch.Tensor:
        token = (kind, name)
        if token not in self.poses:
            obj = self.backend.model.get_geom(name) if kind == "geom" else self.backend.model.get_site(name)
            if obj is None:
                raise KeyError(f"Simulator query references unknown {kind} {name!r}.")
            self.poses[token] = wp.to_torch(obj.get_pose(self.backend.data))
        return self.poses[token]

    def _object_read(self, targets: str | tuple[str, ...], read: Callable[[str], torch.Tensor]) -> ReadRef:
        if isinstance(targets, str):
            return self._view_field(read(targets))
        ref = ReadRef(len(self.fields))
        self.fields[ref] = tuple(_ReadSource(read(name).unsqueeze(1)) for name in targets)
        return ref

    def compile_site_position(self, sites: tuple[str, ...]) -> ReadRef:
        return self._object_read(sites, lambda name: self._pose("site", name)[:, :3])

    def compile_site_quaternion(self, sites: tuple[str, ...]) -> ReadRef:
        return self._object_read(sites, lambda name: self._pose("site", name)[:, 3:7])

    def _geom_snapshot(self, kind: Literal["friction", "response"], name: str) -> torch.Tensor:
        key = (kind, name)
        if key not in self.geom_snapshots:
            if kind == "friction":
                named_geom(self._model, name)
                getter = self.backend.model.get_geom(name).get_friction_override
            else:
                # Raw solref holds the input, not the response derived from the float32 spring.
                getter = self.backend.contact_geom(name).get_contact_response_override
            self.geom_snapshots[key] = getter, wp.to_torch(getter(self.backend.data))
        return self.geom_snapshots[key][1]

    def compile_gravity(self) -> ReadRef:
        return self._view_field(self.backend.gravity)

    def compile_geom_friction(self, geoms: str | tuple[str, ...]) -> ReadRef:
        return self._object_read(geoms, lambda name: self._geom_snapshot("friction", name))

    def compile_geom_contact_response(self, geoms: str | tuple[str, ...]) -> ReadRef:
        return self._object_read(geoms, lambda name: self._geom_snapshot("response", name))

    def compile_geom_contact_impedance(self, geoms: str | tuple[str, ...]) -> ReadRef:
        target = self.backend.contact_impedance
        if isinstance(geoms, str):
            (column,) = self.backend.contact_columns((geoms,))
            return self._view_field(target[:, column])
        return self._columns(self.backend.contact_columns(geoms), target)

    def compile_geom_size(self, geoms: str | tuple[str, ...]) -> ReadRef:
        names = (geoms,) if isinstance(geoms, str) else geoms
        columns = []
        for name in names:
            geom_size_dimensions(named_geom(self._model, name), allow_ellipsoid=False)
            columns.append(self.backend.model.get_geom_index(name))
        sizes = self.backend.geom_size
        if isinstance(geoms, str):
            return self._view_field(sizes[:, columns[0]])
        return self._columns(columns, sizes)

    def compile_geom_position(self, geoms: str | tuple[str, ...]) -> ReadRef:
        return self._object_read(geoms, lambda name: self._pose("geom", name)[:, :3])

    def compile_geom_quaternion(self, geoms: str | tuple[str, ...]) -> ReadRef:
        return self._object_read(geoms, lambda name: self._pose("geom", name)[:, 3:7])

    def compile_geom_linear_velocity(self, geoms: str | tuple[str, ...]) -> ReadRef:
        def velocity(name: str) -> torch.Tensor:
            geom = self.backend.model.get_geom(name)
            if geom is None:
                raise KeyError(f"Simulator query references unknown geom {name!r}.")
            return wp.to_torch(geom.get_linear_velocity(self.backend.data))

        return self._object_read(geoms, velocity)

    def compile_geom_pair_colliding(self, pairs: tuple[tuple[str, str], ...]) -> ReadRef:
        raise NotImplementedError(
            "MotrixSim Warp cannot query collisions at a written pose: "
            "the GPU collision table only refreshes on a physics step."
        )

    def _joint_parameter(self, joints: tuple[str, ...], target: torch.Tensor) -> ReadRef:
        columns = [named_joint(self._model, _query_name(name)).dof_vel_index for name in joints]
        return self._columns(columns, target)

    def compile_joint_armature(self, joints: tuple[str, ...]) -> ReadRef:
        return self._joint_parameter(joints, self.backend.joint_armature)

    def compile_joint_damping(self, joints: tuple[str, ...]) -> ReadRef:
        return self._joint_parameter(joints, self.backend.joint_damping)

    def compile_joint_friction_loss(self, joints: tuple[str, ...]) -> ReadRef:
        return self._joint_parameter(joints, self.backend.joint_friction_loss)

    def compile_actuator_kp(self, actuators: tuple[str, ...]) -> ReadRef:
        return self._columns(self.backend.actuator_columns(actuators), self.backend.actuator_kp)

    def compile_actuator_damping(self, actuators: tuple[str, ...]) -> ReadRef:
        return self._columns(self.backend.actuator_columns(actuators), self.backend.actuator_damping)

    def compile_dof_position(self) -> ReadRef:
        return self._view_field(self.backend.position)

    def compile_dof_velocity(self) -> ReadRef:
        return self._view_field(self.backend.velocity)

    def compile_actuator_ctrl(self, actuators: tuple[str, ...] | None = None) -> ReadRef:
        if actuators is None:
            return self._view_field(self.backend.control)
        return self._columns((self._model.get_actuator(name).index for name in actuators), self.backend.control)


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


class _WarpReadProgram(ReadProgram):
    def __init__(
        self, compiler: WarpReadCompiler, queries: Mapping[str, SimDataQuery], refs: Mapping[str, ReadRef]
    ) -> None:
        backend = compiler.backend
        self._backend = backend
        self._geom_snapshots = tuple(compiler.geom_snapshots.values())
        self._queries = dict(queries)
        outputs: dict[ReadRef, torch.Tensor] = {}
        bindings: list[_ReadBinding] = []
        for key, sources in compiler.fields.items():
            shape = sources[0].tensor.shape
            widths = [source.tensor.size(1) if source.columns is None else source.columns.numel() for source in sources]
            output = torch.empty((shape[0], sum(widths), *shape[2:]), dtype=torch.float32)
            outputs[key] = output.view(shape[0], *compiler.body_shapes[key]) if key in compiler.body_shapes else output
            start = 0
            for source, width in zip(sources, widths, strict=True):
                view = output[:, start : start + width]
                start += width
                if view.numel() != 0:
                    bindings.append(_ReadBinding(view, source))
        self._arena_bytes = sum(out.numel() * out.element_size() for out in outputs.values())
        self._outputs = {key: outputs[canonical] for key, canonical in refs.items()}
        self._bindings = tuple(bindings)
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

        # CUDA graph capture also works with eager Torch on installations without Triton.
        self._read_all = (
            torch.compile(publish, dynamic=False, options={"triton.cudagraphs": False}) if has_triton() else publish
        )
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
            # Keep the source addresses stable for both captured and selected reads.
            if self._geom_snapshots:
                with self._backend.geom_snapshot_io():
                    for getter, source in self._geom_snapshots:
                        source.copy_(wp.to_torch(getter(self._backend.data)))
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
