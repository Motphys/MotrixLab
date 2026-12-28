# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compile-only MuJoCo adapter for the backend-neutral sim boundary."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import torch

from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.backend import RenderConfig, SimBackend, SimBackendCapabilities
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import ModelQuery, SimModel
from motrix_env_core.sim.read import ReadProgram
from motrix_env_core.sim.write import SimWrite, WriteProgram
from motrix_env_mujoco.compiler import MuJoCoSceneCompiler


class MuJoCoSimBackend(SimBackend):
    """Compile-only backend: builds MuJoCo scene models, no live simulation.

    Constructing compiles the scene into an MuJoCo model; every behavior and
    translation member reports its gap loudly. ``num_envs`` carries no
    meaning here and is ignored.
    """

    name = "mujoco"
    capabilities = SimBackendCapabilities(
        env_creation=False,
        env_creation_unavailable_reason=(
            "MuJoCo is currently used for sim2sim deployment and does not yet support "
            "creating environments for training."
        ),
    )

    _GAP = "MuJoCo only compiles scene models; it provides no live simulation."

    def __init__(self, scene, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None) -> None:
        super().__init__(scene, sim, num_envs, render=render)
        self._mujoco_model = MuJoCoSceneCompiler().compile(scene, sim)

    @property
    def num_dof_pos(self) -> int:
        raise NotImplementedError(self._GAP)

    @property
    def num_dof_vel(self) -> int:
        raise NotImplementedError(self._GAP)

    @property
    def num_actuators(self) -> int:
        raise NotImplementedError(self._GAP)

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        raise NotImplementedError(self._GAP)

    def _compile_reads(self, queries) -> ReadProgram:
        raise NotImplementedError(self._GAP)

    @property
    def entity_map(self) -> SceneEntityMap:
        raise NotImplementedError(self._GAP)

    def _compile_model(self, queries: Iterable[ModelQuery]) -> SimModel:
        raise NotImplementedError(self._GAP)

    def _compile_writes(
        self,
        writes: Mapping[str, SimWrite],
        *,
        reset: bool,
        reset_overrides: bool,
        forward_kinematics: bool,
    ) -> WriteProgram:
        raise NotImplementedError(self._GAP)
