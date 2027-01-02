# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""MotrixSim-owned render pipeline: the frontend never touches render types."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import motrixsim as mtx
import numpy as np
import torch
from motrixsim.render import RenderApp, RenderClosedError, RenderSettings

from motrix_env_core.config.scene import SystemCameraCfg
from motrix_env_core.sim.backend import RenderConfig, SimRenderer
from motrix_env_motrixsim_common.keyboard import MotrixSimKeyboard

if TYPE_CHECKING:
    from motrixsim import gpu


class MotrixSimRenderer(SimRenderer):
    """MotrixSim renderer bound to one environment's live data.

    ``config.headless`` selects the mode: an interactive viewer window, or an
    offscreen system-camera frame source for video recording.
    """

    def __init__(
        self,
        model: mtx.SceneModel | gpu.SceneModel,
        data_source: Callable[[], mtx.SceneData | gpu.SceneData],
        config: RenderConfig,
        *,
        num_envs: int,
        render_spacing: float,
        system_camera: SystemCameraCfg,
        render_app: RenderApp | gpu.render.RenderApp | None = None,
    ) -> None:
        self._data_source = data_source
        self._headless = config.headless
        self._closed = False
        self._render = RenderApp(headless=config.headless) if render_app is None else render_app
        offsets = _render_layout(num_envs, render_spacing)
        self._render.launch(model, batch=num_envs, render_offset=offsets, render_settings=_render_settings())
        # SceneCfg is the single source of camera settings in both modes.
        _set_system_camera_view(
            self._render,
            offsets,
            system_camera.lookat,
            system_camera.distance,
            system_camera.elevation,
            system_camera.azimuth,
        )
        self._camera = system_camera
        self.keyboard = None if self._headless else MotrixSimKeyboard(self._render.input)
        self._sync_render_data = True
        self._render.system_camera.active = True

    @property
    def is_closed(self) -> bool:
        return self._closed or self._render.is_closed

    def set_camera_target(self, lookat: Sequence[float]) -> None:
        """Center the configured orbit view on a world-space point."""
        camera = self._camera
        self._render.system_camera.set_view(lookat, camera.distance, camera.elevation, camera.azimuth)

    def render(self) -> bool:
        if self.is_closed:
            return False
        if self._headless:
            self._render.sync(data=self._data_source())
            return True
        try:
            self._render.sync(data=self._data_source() if self._sync_render_data else None)
        except RenderClosedError:
            self.close()
            return False
        if self.is_closed:
            return False
        if self._render.input.is_key_just_pressed("space"):
            self._sync_render_data = not self._sync_render_data
            self._render.system_camera.active = self._sync_render_data
        return True

    def capture(self) -> torch.Tensor:
        if not self._headless:
            raise NotImplementedError(
                "Windowed renderers set no system render target; pass headless=True to capture frames."
            )
        # The capture request rides this frame's sync to the renderer; its map
        # callback only fires on a *later* submit's maintenance (issue #37), so
        # a blocking sync drains the service and guarantees the pixels exist
        # before readback.
        task = self._render.system_camera.capture()
        self._render.sync(data=self._data_source(), wait=True)
        image = task.take_image()
        if image is None:
            raise RuntimeError("system camera capture did not return an image")
        return torch.from_numpy(_normalize_rgb_frame(image.pixels))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.keyboard is not None:
            self.keyboard.bind(None)
        self._render.__exit__(None, None, None)


def _render_layout(num_envs: int, render_spacing: float) -> list[list[float]]:
    cols = int(np.ceil(np.sqrt(num_envs)))
    offsets = []
    for i in range(num_envs):
        row = i // cols
        col = i % cols
        offsets.append([col * render_spacing, row * render_spacing, 0.0])
    return offsets


def _camera_lookat(offsets: list[list[float]], camera_lookat: Sequence[float] | None) -> list[float]:
    if camera_lookat is None:
        offsets_np = np.asarray(offsets, dtype=np.float64)
        return [
            float(np.mean(offsets_np[:, 0])),
            float(np.mean(offsets_np[:, 1])),
            0.75,
        ]
    lookat = np.asarray(camera_lookat, dtype=np.float64).reshape(-1)
    if lookat.shape != (3,):
        raise ValueError(f"camera_lookat must contain 3 values, got {camera_lookat!r}")
    return [float(lookat[0]), float(lookat[1]), float(lookat[2])]


def _set_system_camera_view(
    render: RenderApp | gpu.render.RenderApp,
    offsets: list[list[float]],
    lookat: Sequence[float] | None,
    distance: float,
    elevation: float,
    azimuth: float,
) -> None:
    render.system_camera.set_view(
        _camera_lookat(offsets, lookat),
        float(distance),
        float(elevation),
        float(azimuth),
    )


def _render_settings() -> RenderSettings:
    settings = RenderSettings.performance()
    settings.enable_shadow = True
    return settings


def _normalize_rgb_frame(pixels: np.ndarray) -> np.ndarray:
    frame = np.asarray(pixels)
    if frame.ndim != 3 or frame.shape[-1] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4 frame, got {frame.shape}")
    if frame.shape[-1] == 4:
        frame = frame[..., :3]
    return np.ascontiguousarray(frame, dtype=np.uint8)
