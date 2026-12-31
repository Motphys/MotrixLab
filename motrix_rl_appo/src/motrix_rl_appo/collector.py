# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Spawned environment owner and chunk-aligned inference snapshots."""

from __future__ import annotations

import time
from contextlib import ExitStack
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Event

import gymnasium as gym
import torch

from motrix_env_core.registry import EnvBuildSpec
from motrix_env_core.rl.env import ArrayRLEnv
from motrix_env_core.rl.metrics import CollectedMetrics, merge_collected_metrics
from motrix_env_core.sim.device import execution_device_context
from motrix_rl.log.collector_metrics import CollectorMetrics
from motrix_rl.log.perf_timing import timing_scope_from_perf
from motrix_rl.log.timing import TimingReport, TimingScope
from motrix_rl.transport.common import bind_flat_params, flatten_params, load_flat_params
from motrix_rl.transport.gpu_ipc_ring import GpuIpcTransitionRing
from motrix_rl.transport.ring import HostTransitionRing
from motrix_rl.transport.weight_channel import weight_receiver_for
from motrix_rl.worker import Worker, WorkerContext
from motrix_rl_appo.config import AppoCfg
from motrix_rl_appo.execution import SamplingExecution
from motrix_rl_appo.mean_action_metrics import MeanActionMetrics
from motrix_rl_appo.networks import Actor, Critic, build_actor, build_critic
from motrix_rl_appo.transport import CollectorConnection, CollectorMetadata, GpuRingConnection, chunk_schema


def collector_metadata(env: ArrayRLEnv) -> CollectorMetadata:
    """Resolve network dimensions, rejecting unsupported non-vector observations."""
    spec = env.observation_spec
    if len(spec.policy.space.shape) != 1 or len(spec.value_or_policy.space.shape) != 1:
        raise ValueError(
            "APPO requires flat vector observations; enable flatten_history_dim for observation histories."
        )
    return CollectorMetadata(
        spec.policy.space.shape[0],
        spec.value_or_policy.space.shape[0],
        env.action_space.shape[0],
        spec.policy.history_length,
        spec.value_or_policy.history_length,
        spec.value is None,
    )


def publish_chunk(
    ring: HostTransitionRing | GpuIpcTransitionRing,
    chunk: dict[str, torch.Tensor],
    stop: Event,
    timeout: float,
) -> bool:
    """Retry backpressure and drive lazy IPC publication before collecting again."""
    started = time.monotonic()
    while not stop.is_set():
        if ring.push(chunk):
            break
        if time.monotonic() - started > timeout:
            raise TimeoutError("APPO rollout ring remained full")
        stop.wait(0.001)
    else:
        return False
    issued = ring.write_issued_count
    # A push only enqueues IPC H2D/D2D. Without this poll the final chunk can
    # remain unpublished for an entire rollout (or forever at shutdown).
    while ring.write_completed_count < issued:
        if stop.wait(0.001):
            return False
        if time.monotonic() - started > timeout:
            raise TimeoutError("APPO rollout ring write did not complete")
    return True


@dataclass(frozen=True)
class CollectorReport:
    """Per-chunk sideband reported through the metrics queue.

    ``returns``/``lengths`` are raw completed-episode statistics accumulated
    from unmodified rewards, before any timeout bootstrap reaches the chunk;
    consumers must not recompute them from the chunk's rewards.
    """

    returns: list[float]
    lengths: list[int]
    weight_version: int
    published_version: int
    env_metrics: CollectedMetrics
    reward_terms: dict[str, float]
    timings: TimingReport = TimingReport()


def env_perf_timings(env: ArrayRLEnv) -> tuple[TimingScope, ...]:
    """Preserve environment scope totals and call counts for the collection window."""
    return tuple(timing_scope_from_perf(root) for root in env.perf.snapshot())


class ChunkCollector:
    """Own rollout storage; copy borrowed observations before calling step."""

    def __init__(
        self,
        env: ArrayRLEnv,
        actor: Actor,
        critic: Critic,
        cfg: AppoCfg,
        device: torch.device,
        storage_device: torch.device | None = None,
    ) -> None:
        self.env = env
        self._actor = actor
        self._hidden: torch.Tensor | None = None
        if actor.is_recurrent:
            self._hidden = torch.zeros((env.num_envs, actor.memory_size), dtype=torch.float32, device=device)
        else:
            self._sample = SamplingExecution(actor, cfg.algorithm.execution, device)
        self.critic = critic
        self.cfg = cfg
        self.device = device
        storage_device = storage_device or torch.device("cpu")
        self.state = env.state
        self.env_device = self.state.obs.policy.device
        self._metrics = CollectorMetrics(num_envs=env.num_envs, device=self.env_device, collect_episode_deltas=True)
        spec = env.observation_spec
        self.dims = collector_metadata(env)
        self._mean_metrics = (
            MeanActionMetrics(env.num_envs, self.dims.action_dim, device) if cfg.log_mean_action_metrics else None
        )
        if self._mean_metrics is not None:
            record = self._mean_metrics.record
            self._record_mean = torch.compile(record, fullgraph=True) if cfg.algorithm.execution != "eager" else record
        schema = chunk_schema(
            cfg.rollout_steps,
            spec.policy.frame_space.shape[0],
            spec.value_or_policy.frame_space.shape[0],
            self.dims.action_dim,
            critic_history=self.dims.critic_history,
            critic_uses_policy=self.dims.critic_uses_policy,
            memory_size=actor.memory_size,
        )
        self._storage = {
            field.name: torch.empty(schema.slot_shape(field, env.num_envs), dtype=field.dtype, device=storage_device)
            for field in schema.fields
        }
        # Time-major so nonzero() visits rows in the same order as the sparse
        # history snapshots below. This mask stays local to the collector.
        self._timeouts = torch.empty((cfg.rollout_steps, env.num_envs), dtype=torch.bool, device=self.env_device)
        # Only the newest frame is transported. Snapshot stacked inputs on
        # the environment device before step can overwrite the borrowed view.
        self._pre_action_critic = (
            torch.empty((env.num_envs, self.dims.critic_dim), device=self.env_device)
            if self.dims.critic_history > 1
            else None
        )

    def _copy_observation(self, name: str, observation: torch.Tensor, history: int, step: int) -> None:
        if history == 1:
            self._storage[name][:, step].copy_(observation)
        else:
            window = observation.reshape(self.env.num_envs, history, -1)
            self._storage[name][:, step].copy_(window[:, -1])

    def _bootstrap_timeouts(self, snapshots: list[torch.Tensor]) -> None:
        """Apply gamma * V(s_t) before publication, under this chunk's fixed critic snapshot."""
        steps, lanes = self._timeouts.nonzero(as_tuple=True)
        if not lanes.numel():
            return
        rewards = self._storage["rewards"]
        steps = steps.to(rewards.device)
        lanes = lanes.to(rewards.device)
        frames = self._storage["obs" if self.dims.critic_uses_policy else "critic_obs"]
        history = torch.cat(snapshots) if snapshots else None
        # Bound critic activation memory even when all lanes truncate on every step.
        for start in range(0, lanes.numel(), self.env.num_envs):
            batch = slice(start, start + self.env.num_envs)
            indices = (lanes[batch], steps[batch])
            inputs = history[batch] if history is not None else frames[indices]
            with execution_device_context(self.device):
                values = self.critic(inputs.to(self.device))
            corrected = rewards[indices].to(self.device) + self.cfg.algorithm.gamma * values
            rewards[indices] = corrected.to(rewards.device)

    @torch.no_grad()
    def collect(self) -> tuple[dict[str, torch.Tensor], list[float], list[int], CollectedMetrics, dict[str, float]]:
        """Return borrowed storage, valid until the next collect call.

        The caller must finish publication (including device-copy completion)
        before collecting again and overwriting this carrier.
        """
        chunk = self._storage
        snapshots: list[torch.Tensor] = []
        hidden = self._hidden
        if hidden is not None:
            # The rollout owns the boundary snapshot; live state survives weight refreshes.
            chunk["initial_hidden"].copy_(hidden)
        for step in range(self.cfg.rollout_steps):
            # Snapshot borrowed observations directly into rollout storage.
            # Host transport must not upload to the learner device only to
            # immediately download the same observations back to CPU storage.
            # The action transfer back to the CPU completes this stream before
            # env.step can reuse the borrowed observation. Avoid an earlier host wait.
            obs = self.state.obs.policy.to(self.device, non_blocking=self.device.type == "cuda")
            stored_obs = self.state.obs.policy if chunk["obs"].device == self.env_device else obs
            self._copy_observation("obs", stored_obs, self.dims.obs_history, step)
            if not self.dims.critic_uses_policy:
                self._copy_observation("critic_obs", self.state.obs.value_or_policy, self.dims.critic_history, step)
            if self._pre_action_critic is not None:
                self._pre_action_critic.copy_(self.state.obs.value_or_policy)
            with execution_device_context(self.device):
                if hidden is None:
                    actions, logp, mean = self._sample(obs)
                else:
                    actions, logp, hidden, mean = self._actor.sample_step(obs, hidden)
            env_actions = actions.to(self.env_device)
            stored_actions = env_actions if chunk["actions"].device == self.env_device else actions
            chunk["actions"][:, step].copy_(stored_actions)
            chunk["behaviour_logp"][:, step].copy_(logp)
            state = self.env.step(env_actions)
            self._metrics.record_step(
                reward=state.reward,
                done=state.done,
                reward_terms=state.reward_terms,
                episode_metrics=state.episode_metrics,
            )
            timeout = self._timeouts[step]
            torch.logical_and(state.truncated, ~state.terminated, out=timeout)
            if self._pre_action_critic is not None:
                snapshots.append(self._pre_action_critic[timeout])
            done = state.done
            chunk["rewards"][:, step].copy_(state.reward)
            chunk["dones"][:, step].copy_(done)
            if hidden is not None or self._mean_metrics is not None:
                # Use the owned snapshot for asynchronous H2D, not the environment's reusable done buffer.
                mask = (
                    done
                    if done.device == self.device
                    else chunk["dones"][:, step].to(self.device, non_blocking=self.device.type == "cuda")
                )
                if hidden is not None:
                    hidden.masked_fill_(mask[:, None], 0.0)
                if self._mean_metrics is not None:
                    self._record_mean(mean, mask)
            self.state = state
        self._hidden = hidden
        self._bootstrap_timeouts(snapshots)
        chunk["last_critic_obs"].copy_(self.state.obs.value_or_policy)
        env_metrics = self._metrics.collect_env(self.state.process_metrics())
        if self._mean_metrics is not None:
            env_metrics = merge_collected_metrics(env_metrics, self._mean_metrics.drain())
        episodes = self._metrics.take_episodes()
        return chunk, list(episodes.returns), list(episodes.lengths), env_metrics, self._metrics.collect_reward_terms()


@dataclass(frozen=True)
class CollectorWorker(Worker):
    env_spec: EnvBuildSpec
    num_envs: int
    seed: int
    cfg: AppoCfg
    policy_device: str
    stop: Event
    startup: Connection
    metrics: Queue

    def run(self, context: WorkerContext) -> None:
        with ExitStack() as resources:
            # The learner may have stopped consuming before the queue feeder finishes.
            resources.callback(self.metrics.close)
            resources.callback(self.metrics.cancel_join_thread)
            resources.callback(self.startup.close)
            env = self.env_spec.make(num_envs=self.num_envs, seed=self.seed)
            resources.enter_context(env.device_context())
            if not isinstance(env, ArrayRLEnv):
                raise TypeError("APPO requires a Torch ArrayRLEnv frontend")
            if not isinstance(env.action_space, gym.spaces.Box) or len(env.action_space.shape) != 1:
                raise TypeError("APPO requires a vector Box action space")
            env.reset()
            dims = collector_metadata(env)
            self.startup.send((dims, str(env.device)))
            if not self.startup.poll(self.cfg.worker_timeout):
                raise TimeoutError("APPO learner did not complete collector handshake")
            connection: CollectorConnection = self.startup.recv()
            self.startup.close()
            device = torch.device(self.policy_device)
            ring = connection.ring.endpoint() if isinstance(connection.ring, GpuRingConnection) else connection.ring
            with torch.device("cpu"):
                actor = build_actor(self.cfg.actor, dims.obs_dim, dims.action_dim).to(device).eval()
                critic = build_critic(self.cfg.critic, dims.critic_dim).to(device).eval()
            modules = {"actor": actor, "critic": critic}
            norms = {"actor_norm": actor.obs_normalizer, "critic_norm": critic.obs_normalizer}
            # cuDNN owns the GRU weight layout, so a recurrent actor cannot have its
            # parameters rebound. Its new version lands in one flat snapshot that is
            # copied into the module once per published version.
            staged_actor = flatten_params(actor) if device.type == "cuda" and actor.is_recurrent else None
            flat = (
                None
                if device.type != "cuda"
                else {
                    "actor": bind_flat_params(actor) if staged_actor is None else staged_actor,
                    "critic": bind_flat_params(critic),
                }
            )
            receiver = weight_receiver_for(connection.weights, connection.weight_params)
            collector = ChunkCollector(env, actor, critic, self.cfg, device, torch.device(connection.chunk_device))
            affinity_active = False
            with ExitStack() as affinity_scope:
                while not self.stop.is_set():
                    cycle_started = time.monotonic()
                    with execution_device_context(device):
                        previous = receiver.loaded_version
                        receiver.maybe_load(modules, norms, flat)
                        if staged_actor is not None and receiver.loaded_version != previous:
                            load_flat_params(actor, staged_actor)
                    weight_load_s = time.monotonic() - cycle_started
                    perf = env.perf
                    perf_owns_enable = not perf.enabled
                    perf.reset()
                    perf.enable()
                    rollout_started = time.monotonic()
                    try:
                        chunk, returns, lengths, env_metrics, reward_terms = collector.collect()
                    finally:
                        if perf_owns_enable:
                            perf.disable()
                    rollout_s = time.monotonic() - rollout_started
                    if not affinity_active:
                        # Let lazy runtime helpers initialize with wide affinity;
                        # retain this first real chunk for normal publication.
                        affinity_scope.enter_context(context.cpu_affinity())
                        affinity_active = True
                    env_timings = env_perf_timings(env)
                    publish_started = time.monotonic()
                    if not publish_chunk(ring, chunk, self.stop, self.cfg.worker_timeout):
                        return
                    publish_s = time.monotonic() - publish_started
                    timings = TimingReport(
                        roots=(
                            TimingScope(
                                "collector",
                                time.monotonic() - cycle_started,
                                1,
                                (
                                    TimingScope("weight_load", weight_load_s, 1),
                                    TimingScope("rollout", rollout_s, 1, env_timings),
                                    TimingScope("publish", publish_s, 1),
                                ),
                            ),
                        )
                    )
                    # Publication completes before its sideband: the learner takes
                    # the chunk (releasing ring capacity), then waits for this record.
                    # FIFO pairing keeps durations and data on the same cycle.
                    self.metrics.put(
                        CollectorReport(
                            returns,
                            lengths,
                            receiver.loaded_version,
                            receiver.version,
                            env_metrics,
                            reward_terms,
                            timings,
                        )
                    )
