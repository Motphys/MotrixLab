# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Interactive lifecycle using the installed MotrixSim RenderApp API."""

from motrixsim.render import RenderApp

from motrix_env_motrixsim_common.keyboard import MotrixSimKeyboard


class MotrixSimViewer:
    def __init__(self, camera) -> None:
        self._camera = camera
        self._render = None
        self.keyboard_device = MotrixSimKeyboard()

    def open(self, model) -> None:
        self._render = RenderApp(headless=False)
        try:
            self._render.launch(model, batch=1)
            camera = self._camera
            self._render.system_camera.set_view(
                list(camera.lookat) if camera.lookat is not None else [0.0, 0.0, 0.0],
                camera.distance,
                camera.elevation,
                camera.azimuth,
            )
            self.keyboard_device.bind(self._render.input)
        except BaseException:
            self.close()
            raise

    def is_running(self) -> bool:
        return self._render is not None and not self._render.is_closed

    def sync(self, data) -> None:
        self._render.sync(data=data)

    def close(self) -> None:
        try:
            if self._render is not None:
                self._render.close()
        finally:
            self._render = None
            self.keyboard_device.bind(None)
