# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Batched CUDA physics on a Warp stream ordered with the calling Torch stream."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager

import torch
import warp as wp
from motrixsim import gpu

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.math.quaternion import rotate_inverse, rotate_vector
from motrix_env_core.mdp.terrain import HeightFieldGrid, heightfield_lookup
from motrix_env_core.sim.backend import RenderConfig
from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_motrixsim.backend import _BaseMotrixSimBackend, host_env_ids, validate_env_rows
from motrix_env_motrixsim.model_compiler import heightfield_grid, named_geom
from motrix_env_motrixsim.warp_reads import WarpReadCompiler
from motrix_env_motrixsim.warp_writes import WarpWriteCompiler


class MotrixSimWarpBackend(_BaseMotrixSimBackend):
    render_app_type = gpu.render.RenderApp

    def __init__(self, scene: SceneCfg, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None) -> None:
        super().__init__(scene, sim, num_envs, render=render)
        device = torch.device(sim.device)
        self.device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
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
            self.model = gpu.SceneModel.from_cmodel(
                self.host_model, max_contacts=sim.max_contacts, max_contact_constraints=sim.max_contact_constraints
            )
            self.data = gpu.SceneData(self.model, batch=num_envs)
            self.position = wp.to_torch(self.data.dof_pos)
            self.velocity = wp.to_torch(self.data.dof_vel)
            self.control = wp.to_torch(self.data.actuator_ctrls)
            self._initial_position = self.position.new_tensor(self.host_model.compute_init_dof_pos())
            # The engine reads these device arrays on every step; gain writes go to their columns directly.
            # Like the CPU write plans, a reset only restores the overrides its own fields declare.
            self.gain_overrides = {
                "actuator_kp": wp.to_torch(self.data.actuator_kp_overrides),
                "actuator_damping": wp.to_torch(self.data.actuator_damping_overrides),
            }
        self._stepped = False
        self._steps = 0
        self._validated: tuple[torch.Tensor, int, int] | None = None
        self._terrain: dict[str, float | tuple[HeightFieldGrid, torch.Tensor]] = {}
        with self.physics_stream():
            self.model.forward_kinematic(self.data)
            # Record the physics graph now instead of lazily in the first step. MotrixSim GPU 1.0.0 bakes
            # the model options into this graph: changing them later needs invalidate_bindings(data).
            self.model.capture_step(self.data, stream=self._stream)
        self._write_compiler = WarpWriteCompiler(self)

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

    def world_mask(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(self.data.num_worlds, dtype=torch.bool, device=self.device).index_fill_(0, ids, True)

    def selected_world_ids(self, env_ids: torch.Tensor) -> torch.Tensor:
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("MotrixSim Warp validates selected world indices in eager execution.")
        # Validation copies the selection to the host and synchronizes. Within one control step a reset passes
        # the same tensor to several backend calls (terrain sampling, the write program, the read program);
        # the same object that has not been written in place since is still the selection that was validated.
        # Inference tensors (created under torch.inference_mode) have no version counter, so validate every call.
        validated = self._validated
        version = None if env_ids.is_inference() else env_ids._version
        if (
            version is None
            or validated is None
            or validated[2] != self._steps
            or validated[0] is not env_ids
            or validated[1] != version
        ):
            validate_env_rows(host_env_ids(env_ids), self.data.num_worlds)
            self._validated = None if version is None else (env_ids, version, self._steps)
        return env_ids.to(self.device, dtype=torch.long)

    def sample_terrain_height(self, geom_name: str, env_ids: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        from motrixsim import GeomHField

        ids = self.selected_world_ids(env_ids)
        with self.physics_stream():
            if geom_name not in self._terrain:
                geom = named_geom(self.host_model, geom_name)
                self._terrain[geom_name] = (
                    (
                        heightfield_grid(geom, geom_name, self.device, geom_local=True),
                        wp.to_torch(self.model.get_geom(geom_name).get_pose(self.data)),
                    )
                    if isinstance(geom, GeomHField)
                    else float(geom.local_pose[2])
                )
            xy = xy.to(self.device)
            terrain = self._terrain[geom_name]
            if isinstance(terrain, float):
                return xy.new_full(xy.shape[:-1], terrain, dtype=torch.float32)

            grid, poses = terrain
            pose = poses.index_select(0, ids).reshape(-1, *(1,) * (xy.ndim - 2), 7)
            origin, rotation = pose[..., :3], pose[..., 3:]
            # Match GeomHField.sample_height's world-XY projection at z=0.
            world_xy = torch.nn.functional.pad(xy, (0, 1))
            local = rotate_inverse(rotation, world_xy - origin)
            height = heightfield_lookup(grid, local[..., 0].double(), local[..., 1].double())
            surface = torch.cat((local[..., :2], height[..., None]), dim=-1)
            return (origin[..., 2] + rotate_vector(rotation, surface)[..., 2]).float()

    def _compile_reads(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        with self.physics_stream():
            return WarpReadCompiler(self).compile(queries)

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        with self.physics_stream():
            if substeps > 0 and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("MotrixSim GPU physics stepping uses its own CUDA Graph outside caller capture.")
            for _ in range(substeps):
                self.model.step(self.data, stream=self._stream)
            self._stepped = self._stepped or substeps > 0
            self._steps += 1
            if result is not None:
                # MotrixSim GPU 1.0.0 exposes no per-world step status.
                result.zero_()
