# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import gymnasium
import torch
from skrl.envs.wrappers.torch import Wrapper as SkrlWrapper

from motrix_env_core.array.env import ArrayEnv
from motrix_env_core.renderer import RenderConfig, VideoRecorder, create_renderer
from motrix_env_core.sim.backend import SimRenderer
from motrix_rl.device import index_cuda_device, resolve_training_device


class SkrlTorchEnvWrap(SkrlWrapper):
    """
    Wrap a Motrix ArrayEnv (Direct or Manager frontend) for skrl (PyTorch)

    The environment exposes torch state and consumes torch actions; the
    wrapper flattens observations for SKRL memory and moves them onto the training device.
    """

    # Owners reset explicitly before reading observation spaces or building models.
    _env: ArrayEnv
    _renderer: SimRenderer | VideoRecorder | None = None

    def __init__(self, env: ArrayEnv, render: RenderConfig | None = None) -> None:
        super().__init__(env)
        # Keep CUDA rollouts on the simulator GPU. CPU simulation uses the
        # project's default learning device (CUDA, MPS, or CPU).
        self._device = index_cuda_device(resolve_training_device(env.device))
        with self._env.device_context():
            self._renderer = create_renderer(env, render)

    def reset(self) -> tuple[torch.Tensor, Any]:
        with self._env.device_context():
            state = self._env.initialize()
        return state.obs.policy.flatten(1).to(device=self.device, dtype=torch.float32), {
            "Reward": state.reward_terms,
            "metrics": state.process_metrics(),
        }

    def step(
        self, actions: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Any,
    ]:
        with self._env.device_context():
            state = self._env.step(torch.as_tensor(actions, dtype=torch.float32, device=self._env.device).detach())
        infos = {
            "Reward": state.reward_terms,
            "metrics": state.process_metrics(),
            "episode_metrics": state.episode_metrics,
        }
        if state.final_obs is not None:
            infos["final_obs"] = (
                state.final_obs.env_ids.to(device=self.device, dtype=torch.long),
                state.final_obs.obs.policy.flatten(1).to(device=self.device, dtype=torch.float32),
                state.final_obs.obs.value_or_policy.flatten(1).to(device=self.device, dtype=torch.float32),
            )
        return (
            state.obs.policy.flatten(1).to(device=self.device, dtype=torch.float32),
            state.reward.reshape(-1, 1).to(device=self.device, dtype=torch.float32),
            state.terminated.reshape(-1, 1).to(device=self.device, dtype=torch.bool),
            state.truncated.reshape(-1, 1).to(device=self.device, dtype=torch.bool),
            infos,
        )

    def state(self) -> torch.Tensor:
        return self._env.state.obs.value_or_policy.flatten(1).to(device=self.device, dtype=torch.float32)

    def render(self, *args, **kwargs) -> bool | None:
        if self._renderer is None:
            return None
        with self._env.device_context():
            return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            with self._env.device_context():
                self._renderer.close()
                self._renderer = None

    @property
    def num_envs(self) -> int:
        return self._env.num_envs

    @property
    def observation_space(self) -> gymnasium.Space:
        return self._env.observation_spec.policy.space

    @property
    def state_space(self) -> gymnasium.Space:
        return self._env.observation_spec.value_or_policy.space

    @property
    def action_space(self) -> gymnasium.Space:
        return self._env.action_space
