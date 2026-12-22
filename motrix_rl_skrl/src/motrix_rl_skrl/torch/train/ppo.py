# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import torch
import torch.nn as nn
from motrix_rl_skrl.config import SkrlCfg, SkrlMemoryCfg
from motrix_rl_skrl.diagnostics import SkrlDiagnostics
from motrix_rl_skrl.ppo import SkrlPpoTrainerBase, instantiate_models, ppo_memory_size
from motrix_rl_skrl.torch import wrap_env
from motrix_rl_skrl.torch.models import build_mlp, resolve_activations
from motrix_rl_skrl.torch.preprocessing import DeviceRunningStandardScaler
from skrl.agents.torch.ppo import PPO as BasePPO
from skrl.envs.wrappers.torch import Wrapper
from skrl.models.torch import DeterministicMixin, GaussianMixin, Model
from skrl.resources.schedulers.torch import KLAdaptiveLR
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

from motrix_env_core.renderer import RenderConfig
from motrix_env_core.sim.device import execution_device_context


def _instantiate_memory(memory_cfg: SkrlMemoryCfg, memory_size: int, num_envs: int, device) -> Any:
    """Instantiate a SKRL Memory class based on configuration.

    Args:
        memory_cfg: Memory configuration with class_name and settings
        memory_size: Size of the memory buffer
        num_envs: Number of parallel environments
        device: Device to place memory on

    Returns:
        Instantiated SKRL Memory object

    Raises:
        ValueError: If class_name is not supported
    """
    from skrl.memories.torch import RandomMemory

    # Map class_name to actual Memory class
    memory_classes = {
        "RandomMemory": RandomMemory,
    }

    class_name = memory_cfg.class_name
    if class_name not in memory_classes:
        raise ValueError(f"Unsupported memory class_name: {class_name}. Supported: {list(memory_classes.keys())}")

    MemoryClass = memory_classes[class_name]
    return MemoryClass(memory_size=memory_size, num_envs=num_envs, device=device)


class PPO(BasePPO):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._diagnostics = SkrlDiagnostics()
        self._bootstrap_timeouts = self.cfg.time_limit_bootstrap
        if self._bootstrap_timeouts:
            # SKRL otherwise evaluates the auto-reset state. Its reward hook runs
            # after raw reward logging and before writing the training transition.
            self.cfg.time_limit_bootstrap = False
            self._reward_shaper = self.cfg.rewards_shaper
            self.cfg.rewards_shaper = self._bootstrap_rewards

    def act(
        self, observations: torch.Tensor, states: torch.Tensor | None, *, timestep: int, timesteps: int
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if self._bootstrap_timeouts and self.training and timestep < self.cfg.random_timesteps:
            # SKRL's random-action branch returns before caching a critic value.
            inputs = {
                "observations": self._observation_preprocessor(observations),
                "states": self._state_preprocessor(states),
            }
            result = self.policy.random_act(inputs, role="policy")
            with torch.no_grad(), torch.autocast(device_type=self._device_type, enabled=self.cfg.mixed_precision):
                values, _ = self.value.act(inputs, role="value")
                self._current_values = self._value_preprocessor(values, inverse=True)
            return result
        return super().act(observations, states, timestep=timestep, timesteps=timesteps)

    def _bootstrap_rewards(self, rewards: torch.Tensor, timestep: int, timesteps: int) -> torch.Tensor:
        if self._reward_shaper is not None:
            rewards = self._reward_shaper(rewards, timestep, timesteps)
        # PPO.act cached the unnormalized V(s_t) before stepping the environment.
        return rewards + self.cfg.discount_factor * torch.where(self._timeout, self._current_values.detach(), 0.0)

    def write_tracking_data(self, *, timestep: int, timesteps: int) -> None:
        for key, value in self._diagnostics.collect_episodes().items():
            self.track_data(key, value)
        super().write_tracking_data(timestep=timestep, timesteps=timesteps)

    def record_transition(
        self,
        observations,
        states,
        actions,
        rewards,
        next_observations,
        next_states,
        terminated,
        truncated,
        infos,
        timestep,
        timesteps,
    ) -> None:
        # The env owns these tensors and reuses them on the next step.
        if "episode_metrics" in infos:
            self._diagnostics.record_episodes(infos["episode_metrics"])
        self._timeout = truncated & ~terminated
        # With native bootstrapping off, SKRL 2.1 GAE stops only on terminated.
        # Mark all episode boundaries so reset values cannot enter the old trace.
        done = terminated | truncated
        super().record_transition(
            observations=observations,
            states=states,
            actions=actions,
            rewards=rewards,
            next_observations=next_observations,
            next_states=next_states,
            terminated=done,
            truncated=self._timeout,
            infos=infos,
            timestep=timestep,
            timesteps=timesteps,
        )
        values = self._diagnostics.record_step(
            reward_terms=infos.get("Reward", {}),
            gauges=infos.get("metrics", {}),
            done=done.detach(),
        )
        for key, value in values.items():
            self.track_data(key, value)


class Trainer(SkrlPpoTrainerBase):
    train_backend = "torch"
    checkpoint_format = "pt"
    scheduler_cls = KLAdaptiveLR
    scaler_cls = DeviceRunningStandardScaler
    trainer_cls = SequentialTrainer

    _trainer: SequentialTrainer

    def _wrap_env(self, env, render: RenderConfig | None) -> Wrapper:
        return wrap_env(env, render)

    def _policy_context(self, device):
        return execution_device_context(device)

    def _set_seed(self, seed: int | None) -> None:
        set_seed(seed)

    def _play_context(self):
        return torch.no_grad()

    def _make_model(self, env: Wrapper, rlcfg: SkrlCfg) -> dict[str, Model]:
        if rlcfg.models.factory is not None:
            return instantiate_models(
                rlcfg.models.factory,
                observation_space=env.observation_space,
                state_space=env.state_space,
                action_space=env.action_space,
                device=env.device,
                models_cfg=rlcfg.models,
            )

        policy_cfg = rlcfg.models.policy
        value_cfg = rlcfg.models.value
        separate = rlcfg.models.separate

        policy_acts = resolve_activations(policy_cfg.hidden_activation, policy_cfg.hiddens)
        value_acts = resolve_activations(value_cfg.hidden_activation, value_cfg.hiddens)

        models = {}

        if separate:

            class Policy(GaussianMixin, Model):
                def __init__(self, observation_space, state_space, action_space, device, **kwargs):
                    Model.__init__(
                        self,
                        observation_space=observation_space,
                        state_space=state_space,
                        action_space=action_space,
                        device=device,
                        **kwargs,
                    )
                    GaussianMixin.__init__(
                        self,
                        clip_actions=policy_cfg.clip_actions,
                        clip_log_std=policy_cfg.clip_log_std,
                        min_log_std=policy_cfg.min_log_std,
                        max_log_std=policy_cfg.max_log_std,
                        reduction=policy_cfg.reduction,
                    )
                    self.net = build_mlp(self.num_observations, policy_cfg.hiddens, policy_acts)
                    self.mean_layer = nn.Linear(policy_cfg.hiddens[-1], self.num_actions)
                    self.log_std_parameter = nn.Parameter(torch.full((self.num_actions,), policy_cfg.initial_log_std))

                def compute(self, inputs, role):
                    x = self.net(inputs["observations"])
                    return self.mean_layer(x), {"log_std": self.log_std_parameter}

            class Value(DeterministicMixin, Model):
                def __init__(self, observation_space, state_space, action_space, device, **kwargs):
                    Model.__init__(
                        self,
                        observation_space=observation_space,
                        state_space=state_space,
                        action_space=action_space,
                        device=device,
                        **kwargs,
                    )
                    DeterministicMixin.__init__(self, clip_actions=value_cfg.clip_actions)
                    self.net = build_mlp(self.num_states, value_cfg.hiddens, value_acts)
                    self.value_layer = nn.Linear(value_cfg.hiddens[-1], 1)

                def compute(self, inputs, role):
                    x = self.net(inputs["states"])
                    return self.value_layer(x), {}

            models["policy"] = Policy(
                observation_space=env.observation_space,
                state_space=env.state_space,
                action_space=env.action_space,
                device=env.device,
            )
            models["value"] = Value(
                observation_space=env.observation_space,
                state_space=env.state_space,
                action_space=env.action_space,
                device=env.device,
            )
        else:
            if env.observation_space != env.state_space:
                raise ValueError("Shared SKRL models require observation_space and state_space to match")

            class Shared(GaussianMixin, DeterministicMixin, Model):
                def __init__(self, observation_space, state_space, action_space, device, **kwargs):
                    Model.__init__(
                        self,
                        observation_space=observation_space,
                        state_space=state_space,
                        action_space=action_space,
                        device=device,
                        **kwargs,
                    )
                    GaussianMixin.__init__(
                        self,
                        clip_actions=policy_cfg.clip_actions,
                        clip_log_std=policy_cfg.clip_log_std,
                        min_log_std=policy_cfg.min_log_std,
                        max_log_std=policy_cfg.max_log_std,
                        reduction=policy_cfg.reduction,
                    )
                    DeterministicMixin.__init__(self, clip_actions=value_cfg.clip_actions)
                    self.net = build_mlp(self.num_observations, policy_cfg.hiddens, policy_acts)
                    self.mean_layer = nn.Linear(policy_cfg.hiddens[-1], self.num_actions)
                    self.log_std_parameter = nn.Parameter(torch.full((self.num_actions,), policy_cfg.initial_log_std))
                    self.value_layer = nn.Linear(policy_cfg.hiddens[-1], 1)
                    self._shared_output = None

                def act(self, inputs, role):
                    if role == "policy":
                        return GaussianMixin.act(self, inputs, role=role)
                    elif role == "value":
                        return DeterministicMixin.act(self, inputs, role=role)

                def compute(self, inputs, role):
                    if role == "policy":
                        self._shared_output = self.net(inputs["observations"])
                        return self.mean_layer(self._shared_output), {"log_std": self.log_std_parameter}
                    elif role == "value":
                        shared = (
                            self._shared_output
                            if self._shared_output is not None
                            else self.net(inputs.get("states", inputs["observations"]))
                        )
                        self._shared_output = None
                        return self.value_layer(shared), {}

            models["policy"] = Shared(
                observation_space=env.observation_space,
                state_space=env.state_space,
                action_space=env.action_space,
                device=env.device,
            )
            models["value"] = models["policy"]

        return models

    def _make_agent(
        self, models: dict[str, Model], env: Wrapper, ppo_cfg: dict[str, Any], memory_cfg: SkrlMemoryCfg
    ) -> PPO:
        memory_size = ppo_memory_size(memory_cfg.memory_size, ppo_cfg)
        memory = _instantiate_memory(memory_cfg, memory_size, env.num_envs, env.device)

        agent = PPO(
            models=models,
            memory=memory,
            cfg=ppo_cfg,
            observation_space=env.observation_space,
            state_space=env.state_space,
            action_space=env.action_space,
            device=env.device,
        )
        return agent
