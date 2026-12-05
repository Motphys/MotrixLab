# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Spawned environment owner and chunk-aligned inference snapshots."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from dataclasses import field as dataclasses_field
from multiprocessing.connection import Connection
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Event

import gymnasium as gym
import torch

from motrix_env_core import registry as env_registry
from motrix_env_core.array.env import ArrayEnv
from motrix_env_core.perf import PerfNode
from motrix_rl.log.collector_stats import CollectorStatsTracker
from motrix_rl.log.tensor_window import TensorMetricWindow
from motrix_rl.transport.common import bind_flat_params
from motrix_rl.transport.gpu_ipc_ring import GpuIpcTransitionRing
from motrix_rl.transport.ring import HostTransitionRing
from motrix_rl.transport.weight_channel import weight_receiver_for
from motrix_rl.worker import Worker
from motrix_rl_appo.config import AppoCfg
from motrix_rl_appo.networks import Actor, Critic, build_actor, build_critic
from motrix_rl_appo.transport import CollectorConnection, CollectorMetadata, GpuRingConnection, chunk_schema


def collector_metadata(env: ArrayEnv) -> CollectorMetadata:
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
class CollectorMetrics:
    """Per-chunk sideband reported through the metrics queue.

    ``returns``/``lengths`` are raw completed-episode statistics accumulated
    from unmodified rewards, before any timeout bootstrap reaches the chunk;
    consumers must not recompute them from the chunk's rewards.
    """

    returns: list[float]
    lengths: list[int]
    latency_s: float
    weight_version: int
    published_version: int
    env_metrics: dict[str, float]
    reward_terms: dict[str, float]
    # Mean seconds per env.step call over the chunk's rollout steps, flattened
    # scope paths ("step/physics"); empty when the env exposes no perf
    # instrumentation.
    env_timings: dict[str, float] = dataclasses_field(default_factory=dict)
    # Wall time the previous chunk spent waiting for ring capacity and IPC
    # write completion; nonzero means the learner consumes slower than the
    # collector produces. Zero for the first chunk. Reported with one chunk
    # of lag because the metrics record must precede ring publication.
    publish_s: float = 0.0


def env_perf_timings(env: ArrayEnv) -> dict[str, float]:
    """Flatten scope totals into seconds per root call, preserving subtree shares."""
    timings: dict[str, float] = {}

    def emit(node: PerfNode, prefix: str, root_count: int) -> None:
        path = f"{prefix}{node.name}"
        timings[path] = node.total_ns / root_count / 1e9
        for child in node.children:
            emit(child, f"{path}/", root_count)

    for root in env.perf.snapshot():
        if root.count > 0:
            emit(root, "", root.count)
    return timings


class ChunkCollector:
    """Own rollout storage; copy borrowed observations before calling step."""

    def __init__(
        self,
        env: ArrayEnv,
        actor: Actor,
        critic: Critic,
        cfg: AppoCfg,
        device: torch.device,
        storage_device: torch.device | None = None,
    ) -> None:
        self.env = env
        self.actor = actor
        self.critic = critic
        self.cfg = cfg
        self.device = device
        storage_device = storage_device or torch.device("cpu")
        self.state = env.initialize()
        self.env_device = self.state.obs.policy.device
        self._warned_timeout_approximation = False
        self.stats = CollectorStatsTracker(
            0, num_envs=env.num_envs, device=self.env_device, collect_episode_deltas=True
        )
        self._reward_terms = TensorMetricWindow({}, default_reduction="mean")
        spec = env.observation_spec
        self.dims = collector_metadata(env)
        schema = chunk_schema(
            cfg.rollout_steps,
            spec.policy.frame_space.shape[0],
            spec.value_or_policy.frame_space.shape[0],
            self.dims.action_dim,
            critic_history=self.dims.critic_history,
            critic_uses_policy=self.dims.critic_uses_policy,
        )
        self._storage = {
            field.name: torch.empty(schema.slot_shape(field, env.num_envs), dtype=field.dtype, device=storage_device)
            for field in schema.fields
        }
        # Only the legacy no-final-obs timeout approximation needs a full owned
        # pre-action critic input after env.step overwrites borrowed outputs.
        self._pre_action_critic = (
            torch.empty((env.num_envs, self.dims.critic_dim), device=device) if self.dims.critic_history > 1 else None
        )

    def _copy_observation(self, name: str, observation: torch.Tensor, history: int, step: int) -> None:
        if history == 1:
            self._storage[name][:, step].copy_(observation)
        else:
            window = observation.reshape(self.env.num_envs, history, -1)
            self._storage[name][:, step].copy_(window[:, -1])

    @torch.no_grad()
    def collect(self) -> tuple[dict[str, torch.Tensor], list[float], list[int], dict[str, float], dict[str, float]]:
        """Return borrowed storage, valid until the next collect call.

        The caller must finish publication (including device-copy completion)
        before collecting again and overwriting this carrier.
        """
        chunk = self._storage
        for step in range(self.cfg.rollout_steps):
            obs = self.state.obs.policy.to(self.device)
            self._copy_observation("obs", obs, self.dims.obs_history, step)
            if not self.dims.critic_uses_policy:
                self._copy_observation("critic_obs", self.state.obs.value_or_policy, self.dims.critic_history, step)
            if self._pre_action_critic is not None:
                self._pre_action_critic.copy_(self.state.obs.value_or_policy)
            actions, logp = self.actor.sample(obs)
            chunk["actions"][:, step].copy_(actions)
            chunk["behaviour_logp"][:, step].copy_(logp)
            state = self.env.step(actions.to(self.env_device))
            reward = state.reward.to(self.device, copy=True)
            timeout = state.truncated & ~state.terminated
            if timeout.any():
                final = state.final_obs
                if final is None:
                    if not self._warned_timeout_approximation:
                        logging.getLogger(__name__).warning(
                            "Environment supplies no final_obs; timeout bootstrap uses the pre-action V(s_t) "
                            "approximation instead of the true final-state value"
                        )
                        self._warned_timeout_approximation = True
                    ids = timeout.nonzero(as_tuple=False).flatten().to(self.device)
                    # Step may overwrite borrowed environment observations. The
                    # carrier already owns the actual pre-action critic input.
                    if self._pre_action_critic is not None:
                        critic_obs = self._pre_action_critic
                    else:
                        name = "obs" if self.dims.critic_uses_policy else "critic_obs"
                        critic_obs = chunk[name][:, step].to(self.device)
                    values = self.critic(critic_obs[ids])
                else:
                    # Final observations are compact, not indexed by original env id.
                    selected = timeout[final.env_ids]
                    ids = final.env_ids[selected].to(self.device)
                    if ids.numel() != int(timeout.sum()):
                        raise RuntimeError("APPO final observations do not cover all timeout rows")
                    values = self.critic(final.obs.value_or_policy[selected].to(self.device))
                reward[ids] += self.cfg.algorithm.gamma * values
            done = state.done
            self.stats.record_step(state.reward, done, reward_terms={}, metrics={})
            for name, value in state.reward_terms.items():
                self._reward_terms.record(name, value.detach().float().mean())
            chunk["rewards"][:, step].copy_(reward)
            chunk["dones"][:, step].copy_(done)
            self.state = state
        chunk["last_critic_obs"].copy_(self.state.obs.value_or_policy)
        env_metrics = self.state.process_metrics()
        self.stats.set_env_metrics(env_metrics)
        episodes = self.stats.take_episodes()
        return chunk, list(episodes.returns), list(episodes.lengths), env_metrics, self._reward_terms.stats_and_reset()


@dataclass(frozen=True)
class CollectorWorker(Worker):
    env_name: str
    sim: str | None
    num_envs: int
    seed: int
    cfg: AppoCfg
    policy_device: str
    stop: Event
    startup: Connection
    metrics: Queue

    def run(self) -> None:
        try:
            env = env_registry.make(self.env_name, sim=self.sim, num_envs=self.num_envs, mode="train", seed=self.seed)
            if not isinstance(env, ArrayEnv):
                raise TypeError("APPO requires a Torch ArrayEnv frontend")
            if not isinstance(env.action_space, gym.spaces.Box) or len(env.action_space.shape) != 1:
                raise TypeError("APPO requires a vector Box action space")
            dims = collector_metadata(env)
            self.startup.send(dims)
            if not self.startup.poll(self.cfg.worker_timeout):
                raise TimeoutError("APPO learner did not complete collector handshake")
            connection: CollectorConnection = self.startup.recv()
            self.startup.close()
            device = torch.device(self.policy_device)
            if device.type == "cuda":
                torch.cuda.set_device(device)
            ring = connection.ring.endpoint() if isinstance(connection.ring, GpuRingConnection) else connection.ring
            actor = build_actor(self.cfg.actor, dims.obs_dim, dims.action_dim).to(device).eval()
            critic = build_critic(self.cfg.critic, dims.critic_dim).to(device).eval()
            modules = {"actor": actor, "critic": critic}
            norms = {"actor_norm": actor.obs_normalizer, "critic_norm": critic.obs_normalizer}
            flat = (
                {name: bind_flat_params(module) for name, module in modules.items()} if device.type == "cuda" else None
            )
            receiver = weight_receiver_for(connection.weights, connection.weight_params)
            collector = ChunkCollector(env, actor, critic, self.cfg, device, torch.device(connection.chunk_device))
            publish_s = 0.0
            while not self.stop.is_set():
                receiver.maybe_load(modules, norms, flat)
                started = time.monotonic()
                perf = env.perf
                perf_owns_enable = not perf.enabled
                perf.reset()
                perf.enable()
                try:
                    chunk, returns, lengths, env_metrics, reward_terms = collector.collect()
                finally:
                    if perf_owns_enable:
                        perf.disable()
                # Per-call mean seconds, so the env subtree reads like the
                # bench breakdown of one env.step; shares inside the subtree
                # stay per-call consistent.
                env_timings = env_perf_timings(env)
                # A metrics record precedes its ring publication, so the parent
                # can always pair exactly one record with the next chunk; the
                # publish wait of the previous chunk rides along one slot late.
                self.metrics.put(
                    CollectorMetrics(
                        returns,
                        lengths,
                        time.monotonic() - started,
                        receiver.loaded_version,
                        receiver.version,
                        env_metrics,
                        reward_terms,
                        env_timings,
                        publish_s,
                    )
                )
                publish_started = time.monotonic()
                if not publish_chunk(ring, chunk, self.stop, self.cfg.worker_timeout):
                    return
                publish_s = time.monotonic() - publish_started
        finally:
            self.startup.close()
            # Do not wait for a queue feeder after the consumer has stopped.
            self.metrics.cancel_join_thread()
            self.metrics.close()
