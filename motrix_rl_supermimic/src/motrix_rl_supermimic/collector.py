# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector worker: physics rollout process feeding the transition ring.

Spawned through :class:`motrix_rl.worker.Worker`. Builds its own real
environment and sampling runtime, without constructing an imagined TaskMDP.
Physics runs on CPU; the policy is refreshed from the latest inference
bundle before every block."""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, replace
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Event

import gymnasium as gym
import numpy as np
import torch

from motrix_env_core import registry as env_registry
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_rl.transport.common import bind_flat_params
from motrix_rl.transport.schema import TransitionSchema
from motrix_rl.transport.weight_channel import WeightChannelShared, weight_receiver_for
from motrix_rl.worker import Worker
from motrix_rl_supermimic.collector_history import CollectorHistory
from motrix_rl_supermimic.collector_inputs import CollectorInputs
from motrix_rl_supermimic.config import AgentCfg
from motrix_rl_supermimic.env import SuperMimicEnv, SuperMimicEnvCfg
from motrix_rl_supermimic.networks import NormStatsView, Policy, build_policy
from motrix_rl_supermimic.randomness import derive_seed, model_initialization, resolve_seed
from motrix_rl_supermimic.replay import transition_schema
from motrix_rl_supermimic.transport import connect_producer


def same_observation_group(left: ObservationGroupSpec, right: ObservationGroupSpec) -> bool:
    """Compare serialized observation contracts without Gym's permissive equality."""
    return (
        left.history_length == right.history_length
        and left.flatten_history_dim == right.flatten_history_dim
        and left.frame_space.shape == right.frame_space.shape
        and left.frame_space.dtype == right.frame_space.dtype
        and np.array_equal(left.frame_space.low, right.frame_space.low)
        and np.array_equal(left.frame_space.high, right.frame_space.high)
    )


@dataclass(frozen=True)
class CollectorStartup:
    """Describe the actual frame producer separately from the policy consumer."""

    schema: TransitionSchema
    env_observation_spec: ObservationSpec
    policy_input_spec: ObservationGroupSpec
    action_space: gym.spaces.Box


@dataclass(frozen=True)
class CollectorWorker(Worker):
    """Collector task: configuration and IPC objects only; runtime lives in ``run``."""

    env_name: str
    sim: str | None
    num_envs: int
    seed: int | None
    action_noise: float
    action_limit: float
    block_steps: int
    agent: AgentCfg
    policy_input_spec: ObservationGroupSpec
    policy_device: str
    weight_shared: WeightChannelShared
    weight_params: list[torch.Tensor]
    stop: Event
    errors: Connection
    startup: Connection
    preregister: str | None = None
    amp_dtype: torch.dtype | None = None

    def run(self) -> None:
        env: SuperMimicEnv | None = None
        inputs: CollectorInputs | None = None
        try:
            root_seed = resolve_seed(self.seed)
            env_seed = derive_seed(root_seed, "environment", worker_id=0)
            # Manager numerical terms share the process-default Torch stream.
            torch.manual_seed(env_seed)
            if self.preregister:
                import importlib

                module = importlib.import_module(self.preregister)
                module.register()
            build = env_registry.resolve(self.env_name, sim=self.sim)
            if not isinstance(build.env_cfg, SuperMimicEnvCfg):
                raise TypeError("SuperMimic requires a Manager task configuration inheriting SuperMimicEnvCfg")
            build = replace(build, env_cfg=build.env_cfg.for_collection())
            env = build.make(num_envs=self.num_envs, mode="train", seed=env_seed)
            if not isinstance(env, SuperMimicEnv):
                raise TypeError("SuperMimic requires an environment inheriting SuperMimicEnv")
            observation_spec = env.observation_spec
            if not same_observation_group(observation_spec.policy, replace(self.policy_input_spec, history_length=1)):
                raise ValueError("Collector environment must publish single frames matching the policy input schema")
            obs_dim = self.policy_input_spec.frame_space.shape[0]
            action_dim = env.action_space.shape[0]
            schema = transition_schema(
                state_dim=env.world_state.size, context_dim=env.world_context.size, action_dim=action_dim
            )
            self.startup.send(CollectorStartup(schema, observation_spec, self.policy_input_spec, env.action_space))
            ring = connect_producer(self.startup.recv())
            self.startup.close()

            with model_initialization(derive_seed(root_seed, "model/policy")):
                reference_action = env.cfg.reference_action() if self.agent.pi_ref_skip else None
                pi = build_policy(
                    self.agent,
                    obs_dim,
                    observation_spec["goal"].space.shape[0],
                    action_dim,
                    "cpu",
                    observation_spec=self.policy_input_spec,
                    reference_action=reference_action,
                    amp_dtype=self.amp_dtype,
                )
            inference_dev = torch.device(self.policy_device)
            pi = pi.to(inference_dev)
            receiver = weight_receiver_for(self.weight_shared, self.weight_params)
            flat_params = {"policy": bind_flat_params(pi)} if inference_dev.type == "cuda" else None

            modules: dict[str, Policy] = {"policy": pi}
            norm_views = {"obs_norm": NormStatsView(pi.obs_norm), "goal_norm": NormStatsView(pi.goal_norm)}
            env.initialize()
            env_device = env.device
            exploration = torch.Generator(device=env_device).manual_seed(
                derive_seed(root_seed, "exploration", worker_id=0)
            )
            result = env.state
            receiver.maybe_load(modules, norm_views, flat_params)
            with torch.inference_mode():
                history = CollectorHistory(self.num_envs, self.policy_input_spec, inference_dev)
                if env_device.type == "cpu" and inference_dev.type == "cuda":
                    inputs = CollectorInputs(
                        self.num_envs, obs_dim, observation_spec["goal"].space.shape[0], inference_dev
                    )
                    packed = inputs.transfer(
                        result.obs["policy"].reshape(self.num_envs, obs_dim),
                        result.obs["goal"],
                        torch.ones(self.num_envs, dtype=torch.bool),
                    )
                    history.initialize(packed.frame)
                    goal = packed.goal
                else:
                    history.initialize(result.obs["policy"].reshape(self.num_envs, obs_dim).to(inference_dev))
                while not self.stop.is_set():
                    receiver.maybe_load(modules, norm_views, flat_params)
                    for _ in range(self.block_steps):
                        if inputs is None:
                            goal = result.obs["goal"].to(inference_dev)
                        action = pi(history.window, goal).to(env_device)
                        noise = torch.randn(action.shape, dtype=action.dtype, device=env_device, generator=exploration)
                        action = (action + self.action_noise * noise).clamp(-self.action_limit, self.action_limit)
                        # Transition recording owns pre-reset s1; this consumer
                        # does not bootstrap from timeout observations.
                        result = env.step(action, capture_final_obs=False)
                        # The endpoint is already post-auto-reset. Sim-only resets
                        # preserve history; terminated and truncated lanes repeat-fill.
                        if inputs is not None:
                            packed = inputs.transfer(
                                result.obs["policy"].reshape(self.num_envs, obs_dim), result.obs["goal"], result.done
                            )
                            history.append(packed.frame, packed.episode_reset)
                            goal = packed.goal
                        else:
                            history.append(
                                result.obs["policy"].reshape(self.num_envs, obs_dim).to(inference_dev),
                                result.done.to(inference_dev),
                            )
                        # Both ring producers currently accept host tensors. Keep
                        # this transfer at transport ingress, not in env computation.
                        transition = {name: value.cpu() for name, value in env.snapshot_transition(result).items()}
                        while not ring.push(transition):
                            if self.stop.is_set():
                                return
                            time.sleep(0.001)
                        if self.stop.is_set():
                            return
        except BaseException:
            try:
                self.errors.send(traceback.format_exc())
            except (BrokenPipeError, EOFError, OSError):
                # The original worker failure must still produce a nonzero exit.
                pass
            raise
        finally:
            if inputs is not None:
                inputs.finish()
            self.startup.close()
