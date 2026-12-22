# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector worker: physics rollout process feeding the transition ring.

Spawned through :class:`motrix_rl.worker.Worker`. Builds its own real
environment and sampling runtime, without constructing an imagined TaskMDP.
The policy is refreshed from the latest inference
bundle before every block."""

from __future__ import annotations

import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from multiprocessing.connection import Connection
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Event

import gymnasium as gym
import numpy as np
import torch

from motrix_env_core.metrics import CollectedMetrics
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.perf import Perf
from motrix_env_core.registry import EnvBuildSpec
from motrix_env_core.sim.device import execution_device_context
from motrix_rl.log.collector_metrics import CollectorMetrics
from motrix_rl.log.collector_stats import CompletedEpisodes
from motrix_rl.log.perf_timing import PerfTimingWindow, timing_scope_from_perf
from motrix_rl.log.timing import TimingReport, TimingScope
from motrix_rl.transport.schema import TransitionSchema
from motrix_rl.transport.weight_channel import WeightChannelShared, weight_receiver_for
from motrix_rl.worker import Worker, WorkerContext
from motrix_rl_supermimic.collector_history import CollectorHistory, PerceptionHistoryCache
from motrix_rl_supermimic.collector_inputs import CollectorInputs, InferenceInputs
from motrix_rl_supermimic.config import AgentCfg
from motrix_rl_supermimic.env import SuperMimicEnv, SuperMimicEnvCfg
from motrix_rl_supermimic.randomness import derive_seed, model_initialization, resolve_seed
from motrix_rl_supermimic.replay import transition_schema
from motrix_rl_supermimic.transport import CollectorWeights, connect_producer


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
    action_space: gym.spaces.Box


@dataclass(frozen=True)
class CollectorReport:
    """Published transition sideband; ``valid_env_ids=None`` means every lane is valid."""

    timings: TimingReport
    env_metrics: CollectedMetrics
    reward_terms: dict[str, float]
    valid_env_ids: tuple[int, ...] | None
    completed_episodes: CompletedEpisodes


@dataclass(frozen=True)
class CollectorWorker(Worker):
    """Collector task: configuration and IPC objects only; runtime lives in ``run``."""

    env_spec: EnvBuildSpec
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
    startup: Connection
    timings: Queue
    amp_dtype: torch.dtype | None = None

    def run(self, context: WorkerContext) -> None:
        with execution_device_context(torch.device(self.env_spec.sim_device)):
            self._collect(context)

    def _collect(self, context: WorkerContext) -> None:
        env: SuperMimicEnv | None = None
        inputs: CollectorInputs | None = None
        perf_window: PerfTimingWindow | None = None
        try:
            root_seed = resolve_seed(self.seed)
            env_seed = derive_seed(root_seed, "environment", worker_id=0)
            # Manager numerical terms share the process-default Torch stream.
            torch.manual_seed(env_seed)
            if not isinstance(self.env_spec.env_cfg, SuperMimicEnvCfg):
                raise TypeError("SuperMimic requires a Manager task configuration inheriting SuperMimicEnvCfg")
            sensors = self.env_spec.env_cfg.perception
            env = self.env_spec.make(num_envs=self.num_envs, mode="train", seed=env_seed)
            if not isinstance(env, SuperMimicEnv):
                raise TypeError("SuperMimic requires an environment inheriting SuperMimicEnv")
            env.reset()
            observation_spec = env.observation_spec
            published = replace(self.policy_input_spec, history_length=1)
            if not same_observation_group(observation_spec.policy, published):
                raise ValueError("Collector environment must publish frames matching the policy input schema")
            obs_dim = self.policy_input_spec.frame_space.shape[0]
            action_dim = env.action_space.shape[0]
            schema = transition_schema(
                state_dim=env.world_state.size,
                context_dim=env.world_context.size,
                action_dim=action_dim,
                perception=sensors,
            )
            self.startup.send(CollectorStartup(schema, observation_spec, env.action_space))
            ring = connect_producer(self.startup.recv())
            self.startup.close()

            with model_initialization(derive_seed(root_seed, "model/policy")), torch.device("cpu"):
                pi = env.cfg.build_policy(
                    self.agent,
                    self.policy_input_spec,
                    observation_spec["goal"].space.shape[0],
                    action_dim,
                    self.amp_dtype,
                )
            encoder = None
            if sensors is not None:
                with model_initialization(derive_seed(root_seed, "model/perception")), torch.device("cpu"):
                    encoder = sensors.build_model(self.agent.perception_latent_dim).encoder
            inference_dev = torch.device(self.policy_device)
            pi = pi.to(inference_dev)
            receiver = weight_receiver_for(self.weight_shared, self.weight_params)
            if encoder is not None:
                encoder = encoder.to(inference_dev).eval()
            weights = CollectorWeights(receiver, pi, encoder)
            env_device = env.device
            bound_action = env.cfg.build_action_clamp(env.action_space, env_device, fallback_limit=self.action_limit)
            exploration = torch.Generator(device=env_device).manual_seed(
                derive_seed(root_seed, "exploration", worker_id=0)
            )
            result = env.state

            with execution_device_context(inference_dev):
                weights.load()
            affinity_active = False
            with torch.inference_mode(), ExitStack() as affinity_scope:
                fields = () if sensors is None else sensors.inference_layout
                if env_device.type == "cpu" and inference_dev.type == "cuda":
                    inputs = CollectorInputs(
                        self.num_envs,
                        obs_dim,
                        observation_spec["goal"].space.shape[0],
                        inference_dev,
                        inference_fields=fields,
                    )

                def read_inputs() -> InferenceInputs:
                    frame = result.obs["policy"].reshape(self.num_envs, obs_dim)
                    goal = result.obs["goal"]
                    raw = {f.name: result.obs[f.name].reshape(self.num_envs, *f.per_env_shape) for f in fields}
                    if inputs is not None:
                        return inputs.transfer(frame, goal, result.done, perception=raw)
                    return InferenceInputs(
                        frame.to(inference_dev),
                        goal.to(inference_dev),
                        result.done.to(inference_dev),
                        {f.name: raw[f.name].to(inference_dev, dtype=f.dtype) for f in fields},
                    )

                current = read_inputs()
                length = self.policy_input_spec.history_length
                history = CollectorHistory.from_frame(current.frame, length)
                with execution_device_context(inference_dev):
                    perception_cache = (
                        PerceptionHistoryCache(encoder, current.perception, length) if encoder is not None else None
                    )
                collector_metrics = CollectorMetrics(
                    num_envs=self.num_envs, device=env_device, collect_episode_deltas=True
                )
                perf_window = PerfTimingWindow(env.perf)
                perf_window.start()
                last_metric_sample: float | None = None
                perf = Perf(enabled=True)
                while not self.stop.is_set():
                    for block_step in range(self.block_steps):
                        with perf.scope("collector"):
                            if block_step == 0:
                                with perf.scope("weight_load"), execution_device_context(inference_dev):
                                    if weights.load() and perception_cache is not None:
                                        perception_cache.invalidate()
                            with perf.scope("policy_inference"), execution_device_context(inference_dev):
                                obs = history.window
                                latent = (
                                    perception_cache.window(current.perception)
                                    if perception_cache is not None
                                    else None
                                )
                                action = pi(obs, current.goal, latent=latent).to(env_device)
                                noise = torch.randn(
                                    action.shape, dtype=action.dtype, device=env_device, generator=exploration
                                )
                                action = bound_action(action + self.action_noise * noise)
                            with perf.scope("env_step"):
                                # snapshot_transition owns pre-reset sensor frames, including truncated rows.
                                result = env.step(action, capture_final_obs=False)
                            env_timings = perf_window.snapshot()
                            with perf.scope("input_history"):
                                current = read_inputs()
                                history.append(current.frame, current.episode_reset)
                                if perception_cache is not None:
                                    with execution_device_context(inference_dev):
                                        perception_cache.append(current.perception, current.episode_reset)
                            with perf.scope("publish"):
                                # Statistics stay on the environment device,
                                # independent of transition transport.
                                collector_metrics.record_step(
                                    reward=result.reward,
                                    done=result.done,
                                    reward_terms=result.reward_terms,
                                    episode_metrics=result.episode_metrics,
                                )
                                transition = env.snapshot_transition(result)
                                valid_env_ids = None
                                if bool(env.engine_error_mask.any()):
                                    valid = (~env.engine_error_mask).nonzero(as_tuple=True)[0]
                                    valid_env_ids = tuple(valid.tolist())
                                    # Keep fixed-capacity transport slots, but publish only
                                    # packed valid samples. Padding contains no failed data
                                    # and is never decoded or consumed by the learner.
                                    for name, value in transition.items():
                                        packed = torch.zeros_like(value)
                                        packed[: valid.numel()] = value[valid]
                                        transition[name] = packed
                                while not ring.push(transition):
                                    if self.stop.is_set():
                                        return
                                    time.sleep(0.001)
                        root = timing_scope_from_perf(perf.snapshot()[0])
                        perf.reset()
                        root = TimingScope(
                            root.name,
                            root.total_s,
                            root.calls,
                            tuple(
                                TimingScope(child.name, child.total_s, child.calls, env_timings)
                                if child.name == "env_step"
                                else child
                                for child in root.children
                            ),
                        )
                        published = time.monotonic()
                        # FIFO sideband follows successful publication. The parent
                        # commits the transition before waiting for this record.
                        completed_episodes = collector_metrics.take_episodes()
                        env_metrics = CollectedMetrics()
                        if last_metric_sample is None or published - last_metric_sample >= 1.0:
                            # Reuse the environment's scalar/vector/bool reduction
                            # contract. Names and nonfinite values are not filters.
                            env_metrics = collector_metrics.collect_env(result.process_metrics())
                            last_metric_sample = published
                        elif completed_episodes.returns:
                            # Return/length reporting already synchronized these completed
                            # lanes. Send their metric increments with the same transition,
                            # even when training ends before the next gauge sample.
                            env_metrics = collector_metrics.collect_env({})
                        # Consume borrowed rewards at the per-step host report boundary.
                        reward_terms = collector_metrics.collect_reward_terms()
                        self.timings.put(
                            CollectorReport(
                                timings=TimingReport((root,)),
                                env_metrics=env_metrics,
                                reward_terms=reward_terms,
                                valid_env_ids=valid_env_ids,
                                completed_episodes=completed_episodes,
                            )
                        )
                        if not affinity_active:
                            affinity_scope.enter_context(context.cpu_affinity())
                            affinity_active = True
                        if self.stop.is_set():
                            return
        finally:
            # Shutdown may leave records after the parent stops consuming. Never
            # wait for the child queue feeder while joining this worker.
            self.timings.cancel_join_thread()
            self.timings.close()
            if perf_window is not None:
                perf_window.close()
            if inputs is not None:
                inputs.finish()
            self.startup.close()
