# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Pure simulation and interactive viewing without an environment lifecycle."""

from __future__ import annotations

import math
import time
from types import TracebackType

from motrix_env_core.config.scene import SceneCfg, validate_scene_cfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.backend import RenderConfig, SimBackend, SimRenderer
from motrix_env_core.sim.device import execution_device_context
from motrix_env_core.sim.registry import resolve_env_backend, resolve_sim_placement


class SimApp:
    """Own a live scene and optionally an interactive window. Construction never advances time."""

    def __init__(
        self,
        scene: SceneCfg,
        sim: SimCfg | None = None,
        *,
        num_envs: int = 1,
        backend: str | None = None,
        sim_device: str | None = None,
        render_spacing: float = 1.0,
        render: RenderConfig | None = None,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        if render is not None and (render.headless or render.record is not None):
            raise ValueError("SimApp supports interactive rendering only")
        sim = SimCfg() if sim is None else sim
        sim.validate()
        validate_scene_cfg(scene)
        self._num_envs = num_envs
        self._spacing = render_spacing
        self._renderer: SimRenderer | None = None
        self._config = render or RenderConfig()
        name, self.device = resolve_sim_placement(backend, sim_device)
        with execution_device_context(self.device):
            factory = resolve_env_backend(name)
            self._backend: SimBackend | None = factory(scene, sim, num_envs, render=self._config)
            self._backend.compile_writes({}, reset=True, forward_kinematics=True).execute()
        if render is not None:
            self.open()

    @property
    def sim(self) -> SimBackend:
        if self._backend is None:
            raise RuntimeError("SimApp is closed")
        return self._backend

    def open(self) -> None:
        """Replace the window without resetting the scene."""
        with execution_device_context(self.device):
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None
            self._renderer = self.sim.create_renderer(
                self._config, num_envs=self._num_envs, render_spacing=self._spacing
            )

    def step(self, substeps: int = 1) -> None:
        if type(substeps) is not int or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        with execution_device_context(self.device):
            self.sim.step(substeps)

    def render(self) -> None:
        if self._renderer is None:
            raise RuntimeError("Call open() before rendering")
        with execution_device_context(self.device):
            self._renderer.render()

    def run(self, substeps: int = 1, fps: float = 60) -> None:
        """Present until window close. Zero substeps presents a static scene."""
        if type(substeps) is not int or substeps < 0 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("run requires non-negative integer substeps and positive finite fps")
        if self._renderer is None:
            raise RuntimeError("Call open() before run()")
        while not self._renderer.is_closed:
            deadline = time.monotonic() + 1 / fps
            if substeps:
                self.step(substeps)
            self.render()
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)

    def close(self) -> None:
        with execution_device_context(self.device):
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None
            self._backend = None

    def __enter__(self) -> SimApp:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
