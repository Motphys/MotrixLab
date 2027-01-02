# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Keyboard events shared by environment and deployment windows."""

from motrixsim.render import Input

from motrix_env_core.input.device import KeyboardDevice


class MotrixSimKeyboard(KeyboardDevice):
    def __init__(self, input: Input | None = None) -> None:
        self._input = input
        self._previous: dict[str, bool] = {}
        self._held: dict[str, bool] = {}
        self._down: dict[str, bool] = {}
        self._up: dict[str, bool] = {}

    def bind(self, input: Input | None) -> None:
        self._input = input
        self._previous.clear()
        self._held.clear()
        self._down.clear()
        self._up.clear()

    def poll(self) -> None:
        self._require_input()
        self._previous = self._held
        self._held = {}
        self._down = {}
        self._up = {}
        for key in self._previous:
            self._sample(key)

    def _require_input(self) -> Input:
        if self._input is None:
            raise RuntimeError("Open the MotrixSim viewer before polling keyboard input")
        return self._input

    def _sample(self, key: str) -> None:
        input = self._require_input()
        if key not in self._held:
            held = input.is_key_pressed(key)
            self._held[key] = held
            self._down[key] = input.is_key_just_pressed(key)
            self._up[key] = self._previous.get(key, False) and not held

    def is_key_down(self, key: str) -> bool:
        self._sample(key)
        return self._down[key]

    def is_key_up(self, key: str) -> bool:
        self._sample(key)
        return self._up[key]

    def is_pressing(self, key: str) -> bool:
        self._sample(key)
        return self._held[key]
