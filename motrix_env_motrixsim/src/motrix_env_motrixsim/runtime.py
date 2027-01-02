# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

"""MotrixSim backend: scene compilation, translation surface and live behavior."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TypeVar

import motrixsim as mtx
import numpy as np
import torch

from motrix_env_core.config import SimCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.sim.backend import RenderConfig, SimBackend, SimRenderer
from motrix_env_core.sim.effective_parameters import EffectiveParameterCache
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import (
    ModelQuery,
    SimModel,
)
from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_core.sim.write import SimWrite, WriteProgram
from motrix_env_motrixsim.compiler import MotrixSimSceneCompiler
from motrix_env_motrixsim.sim_data import compile_read_program
from motrix_env_motrixsim.write_compiler import MotrixSimWriteCompiler
from motrix_env_motrixsim_common.model import MotrixSimModelCompiler, build_scene_entity_map
from motrix_env_motrixsim_common.renderer import MotrixSimRenderer
from motrix_env_motrixsim_common.rows import checked_host_rows

_Result = TypeVar("_Result")


class MotrixSimBackend(SimBackend):
    """MotrixSim backend: scene compilation at construction plus live behavior."""

    name = "motrixsim"

    def __init__(self, scene: SceneCfg, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None) -> None:
        super().__init__(scene, sim, num_envs, render=render, effective_parameters=EffectiveParameterCache(num_envs))
        scene_compiler = MotrixSimSceneCompiler()
        self._model: mtx.SceneModel = scene_compiler.compile(scene, sim, render=render)
        self._data: mtx.SceneData = mtx.SceneData(self._model, batch=[num_envs])
        self._step_status = np.zeros(num_envs, dtype=np.int32)
        self._entity_map = build_scene_entity_map(self._model, scene, scene_compiler.entity_actuator_names)
        self._model_compiler = MotrixSimModelCompiler(self._model, self._entity_map)
        self._write_compiler = MotrixSimWriteCompiler(self._model, self._data, self.entity_map)

    @property
    def entity_map(self) -> SceneEntityMap:
        return self._entity_map

    def query_single_world(self, query: Callable[[mtx.SceneModel, mtx.SceneData], _Result]) -> _Result:
        """Run a synchronous native query between steps of a single-world CPU simulation.

        Native adapters may build model-bound solvers here. Borrow both arguments
        read-only for the call. Never retain state views or advance the simulation.
        """
        if self._data.shape != (1,):
            raise ValueError("Single-world queries require num_envs=1")
        return query(self._model, self._data[0])

    def _compile_model(self, queries: Iterable[ModelQuery]) -> SimModel:
        return self._model_compiler.compile(self._scene, queries)

    def _compile_reads(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        return compile_read_program(self._model, self._data, queries, entity_map=self.entity_map)

    @property
    def num_dof_pos(self) -> int:
        return self._model.num_dof_pos

    @property
    def num_dof_vel(self) -> int:
        return self._model.num_dof_vel

    @property
    def num_actuators(self) -> int:
        return self._model.num_actuators

    def create_renderer(
        self,
        config: RenderConfig,
        *,
        num_envs: int,
        render_spacing: float,
    ) -> SimRenderer:
        return MotrixSimRenderer(
            self._model,
            lambda: self._data,
            config,
            num_envs=num_envs,
            render_spacing=render_spacing,
            system_camera=self._scene.system_camera,
        )

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        """Advance with endpoint link kinematics and optional per-row status codes."""
        if result is None:
            self._model.step_n(self._data, substeps, post_kinematics=True)
            return
        if result.device.type == "cpu" and result.is_contiguous():
            # The NumPy view lets the engine write directly into caller-owned storage.
            self._model.step_n(self._data, substeps, result=result.numpy(), post_kinematics=True)
            return
        self._model.step_n(self._data, substeps, result=self._step_status, post_kinematics=True)
        result.copy_(torch.from_numpy(self._step_status))

    def sample_terrain_height(self, geom_name: str, env_ids: torch.Tensor | None, xy: torch.Tensor) -> torch.Tensor:
        """Sample terrain height in the caller's row order."""
        geom = self._model.get_geom(geom_name)
        if geom is None:
            raise KeyError(f"Unknown terrain geom {geom_name!r}.")
        size = self._data.shape[0]
        ids = None if env_ids is None else checked_host_rows(env_ids, size)
        if xy.ndim < 2 or xy.shape[-1] != 2 or xy.shape[0] != (size if env_ids is None else env_ids.numel()):
            raise ValueError("Terrain points must have shape (selected rows, ..., 2).")
        if ids is not None and ids.size == 0:
            return torch.empty(xy.shape[:-1], dtype=torch.float32, device="cpu")
        if hasattr(geom, "sample_height"):
            points = np.ascontiguousarray(xy.detach().cpu().numpy(), dtype=np.float32)
            if ids is None:
                heights = geom.sample_height(self._data, points)
            else:
                # The native mask traverses the selected worlds in ascending order.
                order = np.argsort(ids)
                mask = np.zeros(size, dtype=bool)
                mask[ids] = True
                heights = geom.sample_height(self._data[mask], points[order])[np.argsort(order)]
            return torch.as_tensor(heights, dtype=torch.float32, device="cpu")
        height = float(geom.local_pose[2])
        return torch.full(xy.shape[:-1], height, dtype=torch.float32, device="cpu")

    def _compile_writes(
        self,
        writes: Mapping[str, SimWrite],
        *,
        reset: bool,
        reset_overrides: bool,
        forward_kinematics: bool,
    ) -> WriteProgram:
        return self._write_compiler.compile(
            writes, reset=reset, reset_overrides=reset_overrides, forward_kinematics=forward_kinematics
        )
