# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compile Warp backend reads into persistent device snapshots."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

import motrixsim as mtx
import numpy as np
import torch
import warp as wp

from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_motrixsim.read_compiler import MotrixReadCompiler

if TYPE_CHECKING:
    from motrixsim import gpu

    from motrix_env_motrixsim.warp_runtime import MotrixSimWarpBackend

Projection = Callable[[], torch.Tensor]


def _column_slice(indices: Sequence[int] | np.ndarray) -> slice | None:
    columns = tuple(int(index) for index in indices)
    if not columns:
        return slice(0, 0)
    first = columns[0]
    if columns == tuple(range(first, first + len(columns))):
        return slice(first, first + len(columns))
    return None


class WarpReadCompiler(MotrixReadCompiler):
    """Resolve names and bind device storage once for one SceneData instance."""

    def __init__(self, backend: MotrixSimWarpBackend) -> None:
        super().__init__(backend.host_model)
        self.backend = backend

    def _begin_compile(self) -> None:
        self.fields: dict[str, Projection] = {}
        self.sensors: dict[str, torch.Tensor] = {}
        self.poses: dict[tuple[str, str], torch.Tensor] = {}
        self.link_poses = None
        # Geom pairs of every collision-backed field share one table and one (N, P) snapshot.
        self.pairs: list[tuple[int, int]] = []
        self.found_contacts: dict[str, tuple[int, int]] = {}
        self.collisions: torch.Tensor | None = None

    def _build_program(self) -> ReadProgram:
        return WarpReads(self)

    def _columns(self, key: str, indices: Sequence[int] | np.ndarray, target: torch.Tensor) -> None:
        span = _column_slice(indices)
        if span is not None:
            self._view_field(key, target[:, span])
        else:
            columns = torch.as_tensor(indices, dtype=torch.long, device=target.device)
            self.fields[key] = lambda: target[:, columns]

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
        self.fields[key] = lambda: view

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
                index = torch.tensor(indices, device=self.backend.device)
                self.fields[key] = lambda: poses[:, index, components]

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
            self.fields[key] = lambda: torch.stack(velocities, dim=1)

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
            if name in self.sensors or name in self.found_contacts:
                continue
            model_sensors = self._model.sensors
            if name not in model_sensors.names:
                raise KeyError(f"Simulator query {key!r} references unknown sensor {name!r}.")
            sensor = model_sensors[model_sensors.names.index(name)]
            if isinstance(sensor, (mtx.TouchSensor, mtx.ActuatorSensor, mtx.RaycastCameraSensor)):
                raise NotImplementedError(
                    f"MotrixSim Warp backend query {key!r} cannot read sensor {name!r} ({type(sensor).__name__})."
                )
            if isinstance(sensor, mtx.ContactSensor):
                self.found_contacts[name] = self._collision_span(key, (self._found_only_pair(key, name),))
                continue
            self.sensors[name] = wp.to_torch(self.backend.model.get_sensor_value(name, self.backend.data))
        sources: list[Projection] = []
        for name in names:
            if name in self.found_contacts:
                sources.append(self._collision_columns(*self.found_contacts[name]))
            else:
                sources.append(lambda tensor=self.sensors[name]: tensor)
        if len(sources) == 1:
            self.fields[key] = sources[0]
        else:
            self.fields[key] = lambda: torch.cat([source() for source in sources], dim=1)

    def _found_only_pair(self, key: str, name: str) -> tuple[str, str]:
        # The collision table answers one bit per geom pair, so only a `found`-only declaration of
        # one pair is served. Declarations given as raw XML are not visible here.
        declaration = getattr(self.backend._scene.sensors, name, None)
        if [field.value for field in getattr(declaration, "data", ())] != ["found"]:
            raise NotImplementedError(
                f"MotrixSim Warp backend query {key!r} cannot read sensor {name!r}: Warp serves a "
                "ContactSensor only when ContactSensorCfg declares one geom pair and requests only "
                "the 'found' field."
            )
        return declaration.geom1, declaration.geom2

    def _collision_span(self, key: str, pairs: tuple[tuple[str, str], ...]) -> tuple[int, int]:
        start = len(self.pairs)
        for first, second in self._validate_name_pairs(pairs, key):
            for name in (first, second):
                self._get_geom(name, key)
            self.pairs.append((self.backend.model.get_geom_index(first), self.backend.model.get_geom_index(second)))
        return start, len(pairs)

    def _collision_columns(self, start: int, width: int) -> Projection:
        compiler = self

        def project() -> torch.Tensor:
            return compiler.collisions[:, start : start + width]

        return project

    def compile_raycast_camera_image(self, key: str, sensor: str, field: str) -> None:
        raise NotImplementedError(
            f"MotrixSim Warp backend query {key!r} cannot read raycast camera {sensor!r} output {field!r}."
        )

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

    def compile_geom_pair_colliding(
        self, key: str, pairs: tuple[tuple[str, str], ...], *, pose_fresh: bool = False
    ) -> None:
        if pose_fresh:
            raise NotImplementedError(
                f"MotrixSim Warp backend query {key!r} needs collisions at a written pose: "
                "the GPU collision table only refreshes on a physics step."
            )
        self.fields[key] = self._collision_columns(*self._collision_span(key, pairs))

    def compile_dof_position(self, key: str) -> None:
        self._view_field(key, self.backend.position)

    def compile_dof_velocity(self, key: str) -> None:
        self._view_field(key, self.backend.velocity)

    def compile_actuator_ctrl(self, key: str) -> None:
        self._view_field(key, self.backend.control)


class WarpReads(ReadProgram):
    def __init__(self, compiler: WarpReadCompiler) -> None:
        backend = compiler.backend
        self._backend = backend
        self._queries = compiler.queries
        self._world_mask = torch.ones(backend.data.num_worlds, dtype=torch.bool, device=backend.device)
        if compiler.pairs:
            compiler.collisions = torch.zeros((backend.data.num_worlds, len(compiler.pairs)), device=backend.device)
        outputs = {key: project().to(torch.float32).clone() for key, project in compiler.fields.items()}
        self._arena_bytes = sum(out.numel() * out.element_size() for out in outputs.values())
        self._outputs = {key: outputs[canonical] for key, canonical in compiler.aliases.items()}
        fields = tuple((outputs[key], project) for key, project in compiler.fields.items())

        def publish() -> None:
            for output, project in fields:
                output.copy_(project())

        mask = self._world_mask

        def publish_masked() -> None:
            for output, project in fields:
                rows = mask.reshape((-1,) + (1,) * (output.ndim - 1))
                output.copy_(torch.where(rows, project(), output))

        self._graph = None
        self._masked_graph = None
        self._collisions = compiler.collisions
        self._pair_table = None
        self._collision_result = None
        if compiler.pairs:
            self._pair_table = wp.array(np.array(compiler.pairs, dtype=np.int32), device=backend._warp_device)
        if fields:
            options = {"triton.cudagraphs": False}
            self._read_all = torch.compile(publish, dynamic=False, options=options)
            self._read_masked = torch.compile(publish_masked, dynamic=False, options=options)
            self._read_all()
            self._read_masked()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=backend._torch_stream):
                self._read_all()
            self._masked_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._masked_graph, stream=backend._torch_stream):
                self._read_masked()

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
        if self._graph is None:
            return
        ids = None if env_ids is None else self._backend.selected_world_ids(env_ids)
        if ids is not None and not ids.numel():
            return
        with self._backend.physics_stream():
            if ids is None:
                self._publish_collisions()
                graph, publish = self._graph, self._read_all
            else:
                self._world_mask.zero_().index_fill_(0, ids, True)
                graph, publish = self._masked_graph, self._read_masked
            if torch.cuda.is_current_stream_capturing():
                publish()
            else:
                graph.replay()

    def _publish_collisions(self) -> None:
        # One engine call per full read, on the table left by the last physics step. The engine
        # refreshes that table when a query object is created, so every read creates its own query;
        # a reused one keeps returning the step it was created for. Local reads reuse the snapshot.
        if self._pair_table is None or not self._backend._stepped:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("MotrixSim Warp reads engine collisions in eager execution.")
        self._collision_result = self._backend.model.get_contact_query(self._backend.data).is_colliding(
            self._pair_table
        )
        # The engine allocates a fresh result per call. Keep it alive: the copy below is asynchronous,
        # and the next call replaces this reference only after its own device synchronization.
        self._collisions.copy_(wp.to_torch(self._collision_result))
