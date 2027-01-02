# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import gymnasium
import jax
import jax.numpy as jnp
import torch
from skrl import config
from skrl.envs.wrappers.jax import Wrapper as SkrlWrapper

from motrix_env_core.renderer import RenderConfig, VideoRecorder, create_renderer
from motrix_env_core.rl.env import ArrayRLEnv
from motrix_env_core.sim.backend import SimRenderer


def _as_jnp(value, dtype, device: jax.Device) -> jax.Array:
    """Convert environment outputs on the requested JAX device."""
    if isinstance(value, torch.Tensor):
        value = value.detach()
        if value.is_cuda and device.platform == "gpu" and value.device.index == device.local_hardware_id:
            # The environment reuses its output buffers on later steps.
            snapshot = value.clone(memory_format=torch.contiguous_format)
            return jax.dlpack.from_dlpack(snapshot, device=device).astype(dtype)
        value = value.cpu().numpy()
    return jnp.asarray(value, dtype=dtype, device=device)


class SkrlJaxEnvWrap(SkrlWrapper):
    """
    Wrap the torch-state ArrayRLEnv (DirectRLEnv/ManagerBasedRLEnv) for skrl's JAX path.

    State is placed on the wrapper's JAX device for both rollout and training.
    """

    # Owners reset explicitly before reading observation spaces or building models.
    _env: ArrayRLEnv
    _renderer: SimRenderer | VideoRecorder | None = None

    def __init__(self, env: ArrayRLEnv, render: RenderConfig | None = None) -> None:
        super().__init__(env)
        if self._env.device.type == "cuda":
            self._device = config.jax.parse_device(str(self._env.device))
        with self._env.device_context():
            self._renderer = create_renderer(env, render)

    def reset(self) -> tuple[jax.Array, Any]:
        with self._env.device_context():
            state = self._env.reset()
        return _as_jnp(state.obs.policy, jnp.float32, self.device), {
            "Reward": state.reward_terms,
            "metrics": state.process_metrics(),
        }

    def step(
        self, actions: jax.Array
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        Any,
    ]:
        # DLPack shares same-device actions. Transfer only when simulation uses another device.
        with self._env.device_context():
            state = self._env.step(torch.from_dlpack(actions).to(self._env.device))
        infos = {
            "Reward": state.reward_terms,
            "metrics": state.process_metrics(),
            "episode_metrics": state.episode_metrics,
        }
        return (
            _as_jnp(state.obs.policy, jnp.float32, self.device),
            _as_jnp(state.reward.reshape(-1, 1), jnp.float32, self.device),
            _as_jnp(state.terminated.reshape(-1, 1), jnp.bool_, self.device),
            _as_jnp(state.truncated.reshape(-1, 1), jnp.bool_, self.device),
            infos,
        )

    def state(self) -> jax.Array:
        return _as_jnp(self._env.state.obs.value_or_policy, jnp.float32, self.device)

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
