# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Batched closed-loop experiments on a task environment."""

import torch

from motrix_env_core.base import normalize_reset_ids
from motrix_env_core.controller import EnvController
from motrix_env_core.manager.env import ManagerBasedEnv
from motrix_env_core.observations import EnvObs


class ControlLoop:
    """Coordinate a single task/controller pair inside env.device_context().

    The caller owns the experiment duration and reset decisions. Only explicit
    task resets clear controller state. A simulator-only reset publishes
    the restored observation, so disable such requests for physical endpoint tests.
    """

    def __init__(
        self,
        env: ManagerBasedEnv,
        controller: EnvController,
        *,
        control_groups: tuple[str, ...],
    ) -> None:
        if not isinstance(env, ManagerBasedEnv):
            raise TypeError("ControlLoop requires a ManagerBasedEnv without RL auto-reset")
        self.env = env
        self.controller = controller
        self._groups = control_groups
        self._obs: EnvObs | None = None

    def _inputs(self, obs: EnvObs) -> EnvObs:
        return EnvObs({name: obs[name] for name in self._groups})

    def reset(self, env_ids: torch.Tensor | None = None) -> EnvObs:
        """Reset selected task and controller rows and return the full observation batch."""
        if env_ids is not None:
            env_ids = normalize_reset_ids(env_ids, self.env.device)
        self._obs = None
        obs = self.env.reset(env_ids)
        self.controller.reset(self._inputs(obs), env_ids)
        self._obs = obs
        return obs

    @torch.no_grad()
    def step(self) -> EnvObs:
        """Act on selected groups and return all groups, borrowed until the next step or reset."""
        obs = self._obs
        if obs is None:
            raise RuntimeError("Call ControlLoop.reset() before stepping")
        self._obs = None
        action = self.controller.act(self._inputs(obs))
        self._obs = self.env.step(action)
        return self._obs
