# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from dataclasses import dataclass, field

import gymnasium as gym
import torch

from motrix_env_core.array.env import ArrayEnv, EnvObs, FinalObs
from motrix_env_core.metrics import EpisodeMetricBatch
from motrix_env_core.observations import ObservationSpec
from motrix_env_core.renderer import RenderConfig, create_renderer
from motrix_rl.device import index_cuda_device


@dataclass
class FastSacStepResult:
    """One step's tensors, diagnostics and optional owned pre-reset snapshot.

    Observations follow the frontend's auto-reset semantics. ``final_obs``
    carries truncated rows before reset, or is absent when no snapshot exists.
    It stays on the simulation device until replay or ring storage copies the
    selected frames to its own device.
    """

    obs: torch.Tensor
    critic_obs: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    final_obs: FinalObs | None
    info: dict
    # Borrowed until the next environment step/reset/initialize.
    episode_metrics: Mapping[str, EpisodeMetricBatch] = field(default_factory=dict)


class FastSacEnvWrap:
    """Environment adapter consumed by FastSAC.

    Construct and step the wrapper in the simulation device scope. Owners must
    call reset before reading observation specs or constructing networks.

    Wraps a Motrix environment (``ArrayEnv`` frontends) as the torch-tensor
    vectorized environment consumed by FastSAC. The frontend already exposes
    torch state and consumes torch actions. The wrapper moves observations,
    rewards and done flags to the trainer device. The actor maps its tanh output to the
    action range declared by the environment. The wrapper clips actions on
    the simulation device before stepping. Done
    environments are auto-reset by the environment; the returned observation
    is therefore the post-reset observation for those environments.
    """

    def __init__(self, env: ArrayEnv, device: torch.device, render: RenderConfig | None = None) -> None:
        action_space = env.action_space
        if not isinstance(action_space, gym.spaces.Box):
            raise TypeError("FastSAC supports only Box action spaces.")

        self._env = env
        self.device = index_cuda_device(device)
        self.num_envs = env.num_envs
        # Clamp actions alongside the simulator.
        self._low_t = torch.as_tensor(action_space.low, dtype=torch.float32)
        self._high_t = torch.as_tensor(action_space.high, dtype=torch.float32)

        self._renderer = create_renderer(env, render)

    @property
    def env(self) -> ArrayEnv:
        return self._env

    @property
    def action_low(self) -> torch.Tensor:
        return self._low_t.to(self.device)

    @property
    def action_high(self) -> torch.Tensor:
        return self._high_t.to(self.device)

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        state = self._env.initialize()
        return state.obs.policy.to(self.device), state.obs.value_or_policy.to(self.device)

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._env.observation_spec

    def stage_frames(self, obs: torch.Tensor, critic_obs: torch.Tensor) -> EnvObs:
        spec = self.observation_spec
        # Borrow the newest frame in the fixed time-major layout. The input
        # must remain valid through step and until replay/ring copies it;
        # ManagerEnv's alternating observation buffers provide that lifetime.
        policy = obs[..., -spec.policy.frame_space.shape[-1] :]
        groups = {"policy": policy}
        if spec.value is not None:
            groups["value"] = critic_obs[..., -spec.value.frame_space.shape[-1] :]
        return EnvObs(groups)

    def final_frames(self, result: FastSacStepResult) -> FinalObs | None:
        final = result.final_obs
        if final is None:
            if result.truncated.any():
                raise RuntimeError("FastSAC truncation bootstrap requires pre-reset final observations")
            return None
        return FinalObs(final.env_ids, self.stage_frames(final.obs.policy, final.obs.value_or_policy))

    def step(self, actions: torch.Tensor) -> FastSacStepResult:
        env_actions = torch.clamp(actions.detach().to(self._low_t.device), self._low_t, self._high_t)
        state = self._env.step(env_actions)
        return FastSacStepResult(
            obs=state.obs.policy.to(self.device),
            critic_obs=state.obs.value_or_policy.to(self.device),
            reward=state.reward.to(self.device),
            terminated=state.terminated.to(device=self.device, dtype=torch.bool),
            truncated=state.truncated.to(device=self.device, dtype=torch.bool),
            # None when no row truncated or the implementation does not
            # capture finals.
            final_obs=state.final_obs,
            # Environment metrics are collected as typed summaries at report boundaries.
            info={"Reward": state.reward_terms},
            episode_metrics=state.episode_metrics,
        )

    @property
    def max_episode_steps(self) -> int | None:
        """The environment's time-limit in control steps, or ``None``."""
        return self._env._max_episode_steps()

    def render(self, *args, **kwargs) -> bool | None:
        if self._renderer is None:
            return None
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            with self._env.device_context():
                self._renderer.close()
