# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared boundaries and model construction for the MotrixSim runtimes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import motrixsim as mtx
import numpy as np
import torch
from motrixsim.render import RenderApp

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.backend import RenderConfig, SimBackend, SimRenderer
from motrix_env_core.sim.model import ModelQuery, SimModel
from motrix_env_motrixsim.compiler import MotrixSimSceneCompiler
from motrix_env_motrixsim.model_compiler import MotrixSimModelCompiler
from motrix_env_motrixsim.renderer import MotrixSimRenderer

if TYPE_CHECKING:
    from motrixsim import gpu

    from motrix_env_motrixsim.write_compiler import MotrixWriteCompiler


def host_env_ids(env_ids: torch.Tensor) -> np.ndarray:
    """Normalize a public row selection for host access."""
    if not isinstance(env_ids, torch.Tensor) or env_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("Simulator env_ids must be an integer tensor.")
    if env_ids.ndim != 1:
        raise TypeError("Simulator env_ids must be one-dimensional.")
    return env_ids.detach().to(device="cpu", dtype=torch.long).contiguous().numpy()


def validate_env_rows(ids: np.ndarray, num_worlds: int) -> None:
    """Check row bounds and uniqueness before applying a selection."""
    if np.any(ids < 0) or np.any(ids >= num_worlds):
        raise IndexError("Simulator env_ids are out of range.")
    if np.unique(ids).size != ids.size:
        raise ValueError("Simulator env_ids must not contain duplicates.")


class _BaseMotrixSimBackend(SimBackend):
    name = "motrixsim"
    device = torch.device("cpu")
    render_app_type: type[RenderApp] = RenderApp
    model: mtx.SceneModel | gpu.SceneModel
    data: mtx.SceneData | gpu.SceneData
    _write_compiler: MotrixWriteCompiler

    def __init__(self, scene: SceneCfg, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None) -> None:
        super().__init__(scene, sim, num_envs, render=render)
        self.host_model = MotrixSimSceneCompiler().compile(scene, sim, render=render)
        self._model_compiler = MotrixSimModelCompiler(self.host_model)

    @property
    def model_compiler(self) -> MotrixSimModelCompiler:
        return self._model_compiler

    def compile_model(self, queries: Mapping[str, ModelQuery]) -> SimModel:
        return self.model_compiler.compile(self._scene, queries, device=self.device)

    @property
    def write_compiler(self) -> MotrixWriteCompiler:
        return self._write_compiler

    @property
    def num_dof_pos(self) -> int:
        return self.host_model.num_dof_pos

    @property
    def num_dof_vel(self) -> int:
        return self.host_model.num_dof_vel

    @property
    def num_actuators(self) -> int:
        return self.host_model.num_actuators

    def create_renderer(self, config: RenderConfig, *, num_envs: int, render_spacing: float) -> SimRenderer:
        return MotrixSimRenderer(
            self.model,
            lambda: self.data,
            config,
            num_envs=num_envs,
            render_spacing=render_spacing,
            system_camera=self._scene.system_camera,
            render_app=self.render_app_type(headless=config.headless),
        )
