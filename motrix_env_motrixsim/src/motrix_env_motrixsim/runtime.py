# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""CPU runtime for the MotrixSim backend."""

from __future__ import annotations

from collections.abc import Mapping

import motrixsim as mtx
import numpy as np
import torch

from motrix_env_core.config import SimCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.sim.backend import RenderConfig
from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_motrixsim.backend import _BaseMotrixSimBackend, host_env_ids, validate_env_rows
from motrix_env_motrixsim.model_compiler import named_geom
from motrix_env_motrixsim.sim_data import compile_read_program
from motrix_env_motrixsim.write_compiler import MotrixSimWriteCompiler


class MotrixSimBackend(_BaseMotrixSimBackend):
    """Native CPU simulation on the compiled host model."""

    def __init__(self, scene: SceneCfg, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None) -> None:
        super().__init__(scene, sim, num_envs, render=render)
        self.model = self.host_model
        self.data = mtx.SceneData(self.model, batch=[num_envs])
        self._step_status = np.zeros(num_envs, dtype=np.int32)
        self._write_compiler = MotrixSimWriteCompiler(self.model, self.data)

    def _compile_reads(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        return compile_read_program(self.model, self.data, queries)

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        """Advance the simulator and optionally write per-row status codes."""
        if result is None:
            self.model.step_n(self.data, substeps)
            return
        if result.device.type == "cpu" and result.is_contiguous():
            # The NumPy view lets the engine write directly into caller-owned storage.
            self.model.step_n(self.data, substeps, result=result.numpy())
            return
        self.model.step_n(self.data, substeps, result=self._step_status)
        result.copy_(torch.from_numpy(self._step_status))

    def sample_terrain_height(self, geom_name: str, env_ids: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """Sample terrain height; torch public contract bridged to numpy at the engine edge."""
        geom = named_geom(self.host_model, geom_name)
        ids = host_env_ids(env_ids)
        validate_env_rows(ids, self.data.shape[0])
        if isinstance(geom, mtx.GeomHField):
            points = np.ascontiguousarray(xy.detach().cpu().numpy(), dtype=np.float32)
            return torch.as_tensor(geom.sample_height(self.data[mtx.DisjointIndices(ids)], points), dtype=torch.float32)
        height = float(geom.local_pose[2])
        return torch.full(xy.shape[:-1], height, dtype=torch.float32)


__all__ = ["MotrixSimBackend"]
