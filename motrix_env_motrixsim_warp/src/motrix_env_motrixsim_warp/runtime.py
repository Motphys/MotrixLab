# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Batched CUDA physics on a Warp stream ordered with the calling Torch stream."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from functools import cached_property
from typing import TYPE_CHECKING

import torch
import warp as wp

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.math.quaternion import rotate_inverse, rotate_vector
from motrix_env_core.sim.backend import RenderConfig, SimBackend, SimRenderer
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import ModelQuery, SimModel
from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_core.sim.terrain import HeightFieldGrid, heightfield_lookup
from motrix_env_core.sim.write import SimWrite, WriteProgram
from motrix_env_motrixsim_common.model import MotrixSimModelCompiler, heightfield_grid, named_geom
from motrix_env_motrixsim_common.renderer import MotrixSimRenderer
from motrix_env_motrixsim_common.rows import checked_host_rows, validate_env_ids
from motrix_env_motrixsim_warp.write_compiler import WarpWriteCompiler

if TYPE_CHECKING:
    from motrixsim import gpu


class MotrixSimWarpBackend(SimBackend):
    name = "motrixsim-warp"
    device_type = "cuda"

    def __init__(self, scene: SceneCfg, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None) -> None:
        device = torch.empty(0).device
        if device.type != "cuda":
            raise ValueError("Construct the Warp backend in a CUDA device context")
        # The GPU SDK loads kernels at import time. Keep it on the worker
        # side of metadata discovery and bind its Warp device during import.
        with wp.ScopedDevice(str(device)):
            from motrixsim import gpu

            from motrix_env_motrixsim_warp.compiler import compile_scene

        super().__init__(scene, sim, num_envs, render=render, device=device)
        self._warp_device = wp.get_device(str(self.device))
        # Own the stream on the Torch side and wrap it for Warp. A Warp-created CUDA stream is
        # a blocking stream, so the legacy default stream synchronizes with it implicitly, and
        # capturing a CUDA graph on it fails with the Torch 2.12 / CUDA 13 runtime.
        self._torch_stream = torch.cuda.Stream(self.device)
        self._stream = wp.stream_from_torch(self._torch_stream)
        self._stream.wait_stream(wp.get_stream(self._warp_device))
        self._caller_ready = wp.Event(self._warp_device)
        self._physics_ready = wp.Event(self._warp_device)
        with self.physics_stream():
            self.host_model, self.model, self._entity_map = compile_scene(scene, sim, render=render)
            self._model_compiler = MotrixSimModelCompiler(self.host_model, self.entity_map)
            self.data = gpu.SceneData(self.model, batch=num_envs)
            self.position = wp.to_torch(self.data.dof_pos)
            self.velocity = wp.to_torch(self.data.dof_vel)
            self.control = wp.to_torch(self.data.actuator_ctrls)
            self._step_result = wp.to_torch(self.data.step_result)
            self._initial_position = self.position.new_tensor(self.host_model.compute_init_dof_pos())
            self.model.forward_kinematic(self.data)
            # Record the physics graph now instead of lazily in the first step. MotrixSim GPU bakes
            # the model options into this graph: changing them later needs invalidate_bindings(data).
            self.model.capture_step(self.data, stream=self._stream, post_kinematics=True)
        self.link_wrenches: torch.Tensor | None = None
        self._parameters: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._friction_defaults: dict[str, tuple[gpu.Geom, torch.Tensor]] = {}
        self._terrain: dict[str, float | tuple[HeightFieldGrid, torch.Tensor]] = {}

    @property
    def entity_map(self) -> SceneEntityMap:
        return self._entity_map

    def _compile_model(self, queries: Iterable[ModelQuery]) -> SimModel:
        return self._model_compiler.compile(self._scene, queries)

    def _compile_reads(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        from motrix_env_motrixsim_warp.sim_data import WarpReadCompiler

        with self.physics_stream(), self.device:
            return WarpReadCompiler(self).compile(queries)

    def _compile_writes(
        self, writes: Mapping[str, SimWrite], *, reset: bool, reset_overrides: bool, forward_kinematics: bool
    ) -> WriteProgram:
        with self.physics_stream(), self.device:
            return WarpWriteCompiler(self).compile(
                writes, reset=reset, reset_overrides=reset_overrides, forward_kinematics=forward_kinematics
            )

    @property
    def num_dof_pos(self) -> int:
        return self.host_model.num_dof_pos

    @property
    def num_dof_vel(self) -> int:
        return self.host_model.num_dof_vel

    @property
    def num_actuators(self) -> int:
        return self.host_model.num_actuators

    @property
    def num_links(self) -> int:
        return self.model.num_links

    def create_renderer(self, config: RenderConfig, *, num_envs: int, render_spacing: float) -> SimRenderer:
        from motrixsim import gpu

        return MotrixSimRenderer(
            self.model,
            self._render_data,
            config,
            num_envs=num_envs,
            render_spacing=render_spacing,
            system_camera=self._scene.system_camera,
            render_app=gpu.render.RenderApp(headless=config.headless),
        )

    def _render_data(self) -> gpu.SceneData:
        # The renderer reads back through the SDK default stream.
        self._torch_stream.synchronize()
        return self.data

    def actuator_columns(self, names: tuple[str, ...]) -> tuple[int, ...]:
        if not names:
            raise ValueError("Actuator overrides require at least one actuator.")
        # The SDK also assigns joint slots to floating-base position actuators.
        slots = self.model.low.actuator_model.joint_slots_by_ctrl_index
        columns = []
        for name in names:
            actuator = self.model.get_actuator(name)
            if actuator is None:
                raise KeyError(f"Unknown actuator {name!r}.")
            if actuator.typ != "position":
                raise ValueError(f"Actuator {name!r} does not support Warp gain or damping overrides.")
            indices = slots.get(actuator.index)
            if not indices:
                raise NotImplementedError(f"Warp actuator {name!r} has no gain override slot.")
            (slot,) = indices
            columns.append(slot)
        return tuple(columns)

    def _bind_parameter(self, array: wp.array) -> torch.Tensor:
        """Share the device view across programs and save its reset value once."""
        target = wp.to_torch(array)
        self._parameters.append((target, target[0].clone()))
        return target

    @cached_property
    def actuator_kp(self) -> torch.Tensor:
        return self._bind_parameter(self.data.actuator_kp_overrides)

    @cached_property
    def actuator_damping(self) -> torch.Tensor:
        return self._bind_parameter(self.data.actuator_damping_overrides)

    @cached_property
    def joint_armature(self) -> torch.Tensor:
        return self._bind_parameter(self.data.dof_armature_overrides)

    @cached_property
    def joint_damping(self) -> torch.Tensor:
        return self._bind_parameter(self.data.dof_damping_overrides)

    @cached_property
    def joint_friction_loss(self) -> torch.Tensor:
        return self._bind_parameter(self.data.dof_frictionloss_overrides)

    @cached_property
    def geom_size(self) -> torch.Tensor:
        return self._bind_parameter(self.data.geom_size_overrides)

    @cached_property
    def gravity(self) -> torch.Tensor:
        return self._bind_parameter(self.data.gravity_overrides)

    @cached_property
    def contact_response(self) -> torch.Tensor:
        return self._bind_parameter(self.data.geom_solref_overrides)

    @cached_property
    def contact_impedance(self) -> torch.Tensor:
        return self._bind_parameter(self.data.geom_solimp_overrides)

    def contact_geom(self, name: str) -> gpu.Geom:
        if named_geom(self.host_model, name).visual_only:
            raise NotImplementedError(f"Warp contact parameters require a collidable geom, got {name!r}.")
        return self.model.get_geom(name)

    def contact_columns(self, targets: tuple[str, ...]) -> list[int]:
        columns = []
        for name in targets:
            # The SDK rejects non-impedance contact models at binding time.
            self.contact_geom(name).get_contact_impedance_override_ref(self.data)
            columns.append(self.model.get_geom_index(name))
        return columns

    def bind_friction_write(self, name: str) -> gpu.Geom:
        if name not in self._friction_defaults:
            named_geom(self.host_model, name)
            geom = self.model.get_geom(name)
            snapshot = wp.to_torch(geom.get_friction_override(self.data))
            self._friction_defaults[name] = geom, snapshot[0].clone()
        return self._friction_defaults[name][0]

    @contextmanager
    def geom_snapshot_io(self) -> Iterator[None]:
        # Warp must track the SDK's temporary allocations during Torch capture.
        # Registering a stream twice would replace the graph owned by the outer Warp capture.
        if self._stream.is_capturing and not any(
            stream.cuda_stream == self._stream.cuda_stream for stream in self._warp_device.captures
        ):
            with wp.ScopedCapture(stream=self._stream, external=True, capture_mode=wp.CaptureMode.GLOBAL):
                yield
        else:
            yield

    def write_friction(self, geom: gpu.Geom, values: torch.Tensor, ids: torch.Tensor | None) -> None:
        # The public setter addresses all worlds. Merge selected rows on device.
        with self.geom_snapshot_io():
            if ids is not None:
                merged = wp.to_torch(geom.get_friction_override(self.data))
                merged.index_copy_(0, ids, values.index_select(0, ids))
                values = merged
            geom.set_friction_override(self.data, wp.from_torch(values.contiguous()))

    def reset_parameters(self, ids: torch.Tensor | None) -> None:
        for geom, default in self._friction_defaults.values():
            self.write_friction(geom, default.expand(self.data.num_worlds, -1), ids)
        for target, defaults in self._parameters:
            if ids is None:
                target.copy_(defaults)
            else:
                target.index_copy_(0, ids, defaults.expand(ids.numel(), *defaults.shape))

    @contextmanager
    def physics_stream(self) -> Iterator[None]:
        current = torch.cuda.current_stream(self.device)
        with wp.ScopedStream(self._stream, sync_enter=False, sync_exit=False):
            if current.cuda_stream == self._stream.cuda_stream:
                yield
                return
            caller = wp.stream_from_torch(current)
            self._stream.wait_stream(caller, event=self._caller_ready)
            try:
                with torch.cuda.stream(self._torch_stream):
                    yield
            finally:
                caller.wait_stream(self._stream, event=self._physics_ready)

    def selected_world_ids(self, env_ids: torch.Tensor, *, unique: bool = True) -> torch.Tensor:
        if isinstance(env_ids, torch.Tensor) and env_ids.device.type == "cpu":
            checked_host_rows(env_ids, self.data.num_worlds, unique=unique)
        else:
            validate_env_ids(env_ids)
            if env_ids.device != self.device:
                raise ValueError(f"Simulator env_ids must be on CPU or {self.device}, got {env_ids.device}.")
        # Device-resident indices follow the caller's row-selection contract.
        return env_ids.to(self.device, dtype=torch.long)

    def sample_terrain_height(self, geom_name: str, env_ids: torch.Tensor | None, xy: torch.Tensor) -> torch.Tensor:
        from motrixsim import GeomHField

        ids = None if env_ids is None else self.selected_world_ids(env_ids)
        rows = self.data.num_worlds if ids is None else ids.numel()
        if xy.ndim < 2 or xy.shape[0] != rows or xy.shape[-1] != 2:
            raise ValueError("Terrain points must have shape (selected rows, ..., 2).")
        with self.physics_stream():
            if geom_name not in self._terrain:
                geom = named_geom(self.host_model, geom_name)
                if isinstance(geom, GeomHField):
                    with self.device:
                        grid = heightfield_grid(geom)
                    self._terrain[geom_name] = grid, wp.to_torch(self.model.get_geom(geom_name).get_pose(self.data))
                else:
                    self._terrain[geom_name] = float(geom.local_pose[2])
            xy = xy.to(self.device)
            terrain = self._terrain[geom_name]
            if isinstance(terrain, float):
                return xy.new_full(xy.shape[:-1], terrain, dtype=torch.float32)

            grid, poses = terrain
            selected_poses = poses if ids is None else poses.index_select(0, ids)
            pose = selected_poses.reshape(rows, *(1,) * (xy.ndim - 2), 7)
            origin, rotation = pose[..., :3], pose[..., 3:]
            # Match GeomHField.sample_height's world-XY projection at z=0.
            world_xy = torch.nn.functional.pad(xy, (0, 1))
            local = rotate_inverse(rotation, world_xy - origin)
            height = heightfield_lookup(grid, local[..., 0].double(), local[..., 1].double())
            surface = torch.cat((local[..., :2], height[..., None]), dim=-1)
            return (origin[..., 2] + rotate_vector(rotation, surface)[..., 2]).float()

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        if substeps < 0:
            raise ValueError("substeps must be nonnegative")
        if substeps == 0:
            # A zero-step request leaves the SDK's previous diagnostics in place.
            if result is not None:
                result.zero_()
            return
        with self.physics_stream():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("MotrixSim GPU physics stepping uses its own CUDA Graph outside caller capture.")
            self.model.step_n(self.data, substeps, stream=self._stream, post_kinematics=True)
            if result is not None:
                result.copy_(self._step_result)
            elif self._step_result.any():
                raise RuntimeError(
                    "MotrixSim Warp physics step failed. Pass a result buffer for per-world error codes."
                )
