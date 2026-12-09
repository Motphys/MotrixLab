# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector: samples the environment with a local (inference-only) policy copy.

Holds its own :class:`~motrix_rl_builtin.fastsac.networks.Actor` and read-only
:class:`~motrix_rl_builtin.fastsac.buffer.EmpiricalNormalization`, both refreshed from
the learner via its :class:`~motrix_rl_builtin.fastsac.async_impl.transport.WeightReceiver` endpoint. Each step
mirrors the sync collector phase (``agent.py`` collect phase) exactly: decide
action -> ``env.step`` -> push the transition batch to the shared ring -> update
episode bookkeeping. The normalizer is used read-only (``update=False``), matching
the sync ``act()`` path — only the learner ever updates normalizer stats.
"""

from __future__ import annotations

import time

import torch
from torch import nn

from motrix_env_core.sim.device import execution_device_context
from motrix_rl.log.collector_metrics import CollectorMetrics
from motrix_rl.log.collector_stats import CollectorStats
from motrix_rl.log.perf_timing import PerfTimingWindow
from motrix_rl.log.timing import TimingReport, TimingScope, TimingWindow
from motrix_rl_builtin.fastsac.async_impl.transport import (
    Control,
    FinalObsPayload,
    GpuIpcTransitionRing,
    HostTransitionRing,
    WeightReceiver,
    bind_flat_params,
)
from motrix_rl_builtin.fastsac.buffer import EmpiricalNormalization
from motrix_rl_builtin.fastsac.config import FastSacAgentCfg, FastSacCfg
from motrix_rl_builtin.fastsac.networks import Actor
from motrix_rl_builtin.fastsac.wrap import FastSacEnvWrap


class _CollectorPolicy(nn.Module):
    """Read-only normalizer + stochastic actor callable compiled as one graph."""

    def __init__(self, actor: Actor, obs_normalizer: nn.Module):
        super().__init__()
        self.actor = actor
        self.obs_normalizer = obs_normalizer

    def _normalize(self, obs: torch.Tensor) -> torch.Tensor:
        if isinstance(self.obs_normalizer, EmpiricalNormalization):
            return self.obs_normalizer(obs, update=False)
        return obs

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor.explore(self._normalize(obs), deterministic=False)

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor.explore(self._normalize(obs), deterministic=True)


class Collector:
    def __init__(
        self,
        env: FastSacEnvWrap,
        cfg: FastSacCfg,
        obs_dim: int,
        act_dim: int,
        action_scale: torch.Tensor,
        action_bias: torch.Tensor,
        ring: HostTransitionRing | GpuIpcTransitionRing,
        weights: WeightReceiver,
        control: Control,
        collector_device: torch.device,
        is_resume: bool = False,
        collector_id: int = 0,
    ):
        self.env = env
        self.cfg = cfg
        self.async_options = cfg.trainer.async_options
        acfg: FastSacAgentCfg = cfg.agent
        self.device = collector_device
        self.env_device = env.env.device
        self.num_envs = env.num_envs
        self.act_dim = act_dim
        self.ring = ring
        self.weights = weights
        self.control = control
        self.collector_id = collector_id
        self.is_resume = is_resume
        self._perf_window = PerfTimingWindow(env.env.perf)
        self._learning_starts = acfg.learning_starts

        self.actor = Actor(
            n_obs=obs_dim,
            n_act=act_dim,
            hidden_dim=acfg.actor_hidden_dim,
            log_std_max=acfg.log_std_max,
            log_std_min=acfg.log_std_min,
            use_tanh=acfg.use_tanh,
            use_layer_norm=acfg.use_layer_norm,
            action_scale=action_scale,
            action_bias=action_bias,
            device=self.device,
        )
        self.actor.eval()
        if acfg.obs_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=obs_dim, device=self.device)
        else:
            self.obs_normalizer = torch.nn.Identity()
        self.obs_normalizer.eval()  # read-only: never updates stats on the collector
        self._policy = _CollectorPolicy(self.actor, self.obs_normalizer)
        self._policy_runtime = self._policy
        self._amp_enabled = bool(self.async_options.collector_amp) and self.device.type == "cuda"
        amp_dtypes = {"fp16": torch.float16, "bf16": torch.bfloat16}
        try:
            self._amp_dtype = amp_dtypes[self.async_options.collector_amp_dtype.lower()]
        except KeyError as exc:
            raise ValueError("collector_amp_dtype must be 'fp16' or 'bf16'") from exc

        # MPS has no pinned host memory, CUDA graphs or stream-ordered copies;
        # it shares the staged-host path with plain CPU staging buffers.
        self._is_cuda = self.device.type == "cuda"
        self._flat_params = bind_flat_params(self.actor) if self._is_cuda else None
        self._obs_host = None
        self._obs_device = None
        self._actions_host = None
        if self.device.type in ("cuda", "mps") and self.env_device.type == "cpu":
            pin = self._is_cuda
            self._obs_host = torch.empty((self.num_envs, obs_dim), dtype=torch.float32, device="cpu", pin_memory=pin)
            self._obs_device = torch.empty_like(self._obs_host, device=self.device)
            self._actions_host = torch.empty(
                (self.num_envs, act_dim), dtype=torch.float32, device="cpu", pin_memory=pin
            )
        if self._is_cuda and bool(self.async_options.collector_compile):
            import torch._inductor.config as inductor_config

            inductor_config.compile_threads = 1
            self._policy_runtime = torch.compile(self._policy, mode="reduce-overhead")

        self._action_scale = self.actor.action_scale.detach().to(self.env_device)
        self._action_bias = self.actor.action_bias.detach().to(self.env_device)

        # rollout state
        self.obs = None
        self.critic_obs = None
        self._metrics = CollectorMetrics(num_envs=self.num_envs, device=self.env_device)
        self._timing = TimingWindow()
        self._sync_stage_seconds = {"wait_writer": 0.0, "host_snapshot": 0.0, "actor_load": 0.0}
        self._wait_started: float | None = None

    def reset(self, obs: torch.Tensor, critic_obs: torch.Tensor) -> None:
        """Start collecting from the owner's explicit environment reset."""
        self.obs, self.critic_obs = obs, critic_obs
        self._metrics.reset_episodes()
        self._perf_window.start()

    def _autocast(self):
        if self._amp_enabled:
            return torch.autocast(device_type="cuda", dtype=self._amp_dtype)
        import contextlib

        return contextlib.nullcontext()

    @torch.no_grad()
    def _infer(self, obs: torch.Tensor) -> torch.Tensor:
        if self._obs_host is None:
            with execution_device_context(self.device), self._autocast():
                actions = self._policy_runtime(obs.to(self.device))
            # Graph-backed inference can reuse its output on the next replay.
            return (
                actions.clone() if actions.device == self.env_device and self._is_cuda else actions.to(self.env_device)
            )

        self._obs_host.copy_(obs)
        self._obs_device.copy_(self._obs_host, non_blocking=True)
        with execution_device_context(self.device), self._autocast():
            device_actions = self._policy_runtime(self._obs_device)
        self._actions_host.copy_(device_actions, non_blocking=True)
        # reduce-overhead may reuse CUDA Graph output storage. Complete D2H
        # before returning so the next replay cannot overwrite env actions.
        if self._is_cuda:
            torch.cuda.current_stream(self.device).synchronize()
        return self._actions_host

    def warmup_inference(self) -> None:
        """Compile/warm the fixed collector batch shape before the first env step."""
        if self.device.type == "cuda" and bool(self.async_options.collector_compile):
            self._infer(self.obs)
            self._infer(self.obs)

    @torch.no_grad()
    def _sample_actions(self, warming: bool) -> torch.Tensor:
        if warming and not self.is_resume:
            actions = torch.empty(self.num_envs, self.act_dim, device=self.env_device).uniform_(-1.0, 1.0)
            return actions * self._action_scale + self._action_bias
        return self._infer(self.obs)

    def sync_weights(self, *, record_timing: bool = False) -> None:
        with execution_device_context(self.device):
            version, wait_writer_s, host_snapshot_s, actor_load_s = self.weights.maybe_load(
                {"actor": self.actor},
                {"obs": self.obs_normalizer},
                flat_params=None if self._flat_params is None else {"actor": self._flat_params},
            )
        if record_timing:
            self._sync_stage_seconds["wait_writer"] = wait_writer_s
            self._sync_stage_seconds["host_snapshot"] = host_snapshot_s
            self._sync_stage_seconds["actor_load"] = actor_load_s

    @property
    def policy_lag(self) -> int:
        """How many published versions behind the collector's local policy is."""
        return self.weights.lag

    # ------------------------------------------------------------------ step
    def step_once(self) -> bool:
        """Publish one step after checking slot and worst-case final-row capacity.

        The SPSC producer is the only allocator and the consumer only frees
        capacity, so the pre-step check guarantees this step can be published.
        """
        now = time.perf_counter()
        if self.ring.is_full():
            if self._wait_started is None:
                self._wait_started = now
            return False

        waited = self._wait_started is not None
        wait_s = now - self._wait_started if waited else 0.0
        self._wait_started = None

        steps = self.control.collector_steps_at(self.collector_id)
        warming = steps < self._learning_starts
        t_sample = time.perf_counter()
        actions = self._sample_actions(warming)
        t_env = time.perf_counter()
        frame = self.env.stage_frames(self.obs, self.critic_obs)
        result = self.env.step(actions)
        t_payload = time.perf_counter()
        final_payload = None
        if self.ring.payload_store is not None:
            final = self.env.final_frames(result)
            if final is not None:
                final_payload = FinalObsPayload(
                    final.env_ids,
                    final.obs.policy,
                    final.obs.value_or_policy,
                )
        rewards = result.reward.detach()
        terminated = result.terminated.detach().long()
        truncated = result.truncated.detach().long()
        t_push = time.perf_counter()
        # Capacity was established before stepping; no other producer can use it.
        self.ring.push(
            {
                "obs": frame.policy.detach(),
                "critic_obs": frame.value_or_policy.detach(),
                "actions": actions.detach(),
                "rewards": rewards,
                "dones": terminated,
                "truncations": truncated,
            },
            payload=final_payload,
        )
        t_bookkeep = time.perf_counter()

        self._metrics.record_step(
            reward=result.reward,
            done=result.terminated | result.truncated,
            reward_terms=result.info.get("Reward", {}),
            episode_metrics=result.episode_metrics,
        )
        self.obs = result.obs
        self.critic_obs = result.critic_obs
        self.control.inc_collector_steps(self.collector_id)
        t_sync = time.perf_counter()

        for key in self._sync_stage_seconds:
            self._sync_stage_seconds[key] = 0.0
        polled = (
            self.control.collector_steps_at(self.collector_id) % max(self.async_options.weight_poll_interval, 1) == 0
        )
        if polled:
            self.sync_weights(record_timing=True)
        t_done = time.perf_counter()

        self._timing.record(
            TimingReport(
                (
                    TimingScope(
                        "collector",
                        t_done - t_sample + wait_s,
                        1,
                        (
                            TimingScope("wait", wait_s, int(waited)),
                            TimingScope("sample_actions", t_env - t_sample, 1),
                            TimingScope("env_step", t_payload - t_env, 1),
                            TimingScope("payload", t_push - t_payload, 1),
                            TimingScope("push", t_bookkeep - t_push, 1),
                            TimingScope("bookkeep", t_sync - t_bookkeep, 1),
                            TimingScope(
                                "sync",
                                t_done - t_sync if polled else 0.0,
                                int(polled),
                                tuple(
                                    TimingScope(key, seconds, 1)
                                    for key, seconds in self._sync_stage_seconds.items()
                                    if seconds > 0.0
                                ),
                            ),
                        ),
                    ),
                )
            )
        )
        return True

    # ------------------------------------------------------------------ stats
    def snapshot_stats(self) -> CollectorStats:
        """Assemble owned episode, observation and profiler reporting windows."""
        episodes = self._metrics.snapshot_episodes()
        timings = self._timing.snapshot()
        children = self._perf_window.snapshot()

        def attach(scope: TimingScope) -> TimingScope:
            if scope.name == self._perf_window.parent:
                return TimingScope(scope.name, scope.total_s, scope.calls, children)
            return TimingScope(scope.name, scope.total_s, scope.calls, tuple(attach(child) for child in scope.children))

        result = CollectorStats(
            collector_id=self.collector_id,
            episodes=episodes.episodes,
            mean_return=episodes.mean_return,
            mean_episode_length=episodes.mean_episode_length,
            reward_terms=self._metrics.collect_reward_terms(),
            env_metrics=self._metrics.collect_env(self.env.env.state.process_metrics()),
            diagnostics={"policy_lag": float(self.policy_lag)},
            timings=TimingReport(tuple(attach(root) for root in timings.roots)),
        )
        self._timing.clear()
        return result

    def close(self) -> None:
        """Release profiling ownership without closing the borrowed environment."""
        self._perf_window.close()
