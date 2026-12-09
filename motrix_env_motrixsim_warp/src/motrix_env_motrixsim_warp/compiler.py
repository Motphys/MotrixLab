# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compile the host scene and bind its Warp model."""

import motrixsim as mtx
from motrixsim import gpu

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.backend import RenderConfig
from motrix_env_motrixsim_common.scene import MotrixSimSceneCompiler


def compile_scene(
    scene: SceneCfg, sim: SimCfg, *, render: RenderConfig | None
) -> tuple[mtx.SceneModel, gpu.SceneModel]:
    """Translate the scene on the host, then bind the engine model on the active Warp device."""
    host_model = MotrixSimSceneCompiler().compile(scene, sim, render=render)
    model = gpu.SceneModel.from_cmodel(
        host_model, max_contacts=sim.max_contacts, max_contact_constraints=sim.max_contact_constraints
    )
    return host_model, model
