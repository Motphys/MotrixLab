# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import random
import time
from pathlib import Path

import numpy as np
import torch

from motrix_env_core.renderer import RenderConfig
from motrix_rl import checkpoints
from motrix_rl.console import TrainingPanelSession
from motrix_rl.contracts import TrainerBase, TrainerContext
from motrix_rl.device import resolve_training_device
from motrix_rl.log.collector_stats import CollectorStats, EpisodeStatsTracker
from motrix_rl.log.schedule import IterationLogSchedule
from motrix_rl.log.tensor_window import TensorMetricWindow, scalar_metrics_to_host
from motrix_rl.log.timing import TimingReport, TimingScope, TimingWindow
from motrix_rl.log.training_logger import TrainingLogger
from motrix_rl.log.training_metrics import TrainingMetrics
from motrix_rl_builtin.fastsac.agent import FastSacAgent
from motrix_rl_builtin.fastsac.config import FastSacCfg
from motrix_rl_builtin.fastsac.sync.metrics import metric_values
from motrix_rl_builtin.fastsac.wrap import FastSacEnvWrap

# Enable TF32 matmul on Ampere+ GPUs. SAC training has no precision concern with
# TF32 (10 mantissa bits), and the speedup is meaningful when AMP is off.
# Auto-noop on pre-Ampere GPUs.
torch.set_float32_matmul_precision("high")


class Trainer(TrainerBase):
    def __init__(
        self,
        *,
        context: TrainerContext[FastSacCfg],
    ) -> None:
        env_name = context.env_name
        self._rlcfg = context.rl_cfg
        self._env_name = env_name
        self._env_spec = context.resolve_env()
        self._render = context.render
        self._resume_from = context.resume_from
        self._context = context

    # ------------------------------------------------------------------ setup
    def _device(self, sim_device: torch.device) -> torch.device:
        return resolve_training_device(sim_device, self._rlcfg.device)

    def _make_env(
        self,
        num_envs: int,
        render: RenderConfig | None,
        mode: str = "train",
    ) -> FastSacEnvWrap:
        env = self._env_spec.make(
            num_envs=num_envs,
            mode=mode,
            seed=self._context.seed,
            headless=render.headless if render else False,
            record=render.record if render else None,
        )
        return FastSacEnvWrap(env, self._device(env.device), render=render)

    def _make_agent(self, env: FastSacEnvWrap) -> FastSacAgent:
        inner = env.env
        obs_dim = inner.observation_spec.policy.space.shape[-1]
        critic_obs_dim = inner.observation_spec.value_or_policy.space.shape[-1]
        act_dim = inner.action_space.shape[-1]
        device = env.device
        low = env.action_low
        high = env.action_high
        action_scale = (high - low) / 2.0
        action_bias = (high + low) / 2.0
        return FastSacAgent(
            obs_dim=obs_dim,
            critic_obs_dim=critic_obs_dim,
            act_dim=act_dim,
            num_envs=env.num_envs,
            cfg=self._rlcfg.agent,
            device=device,
            action_scale=action_scale,
            action_bias=action_bias,
            observation_spec=env.observation_spec,
            final_obs_bootstrap=env.max_episode_steps is not None,
        )

    def _set_seed(self, seed: int | None) -> None:
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # ------------------------------------------------------------------ train
    def train(self) -> None:
        self._set_seed(self._context.seed)

        if self._context.logging.backend != "tensorboard":
            raise ValueError("FastSAC supports only the 'tensorboard' logging backend.")

        run_dir = self._context.run_dir
        env = self._make_env(self._context.num_envs, render=self._render)
        obs, critic_obs = env.reset()
        if self._context.run is not None:
            from motrix_rl.runs import annotate_run

            annotate_run(run_dir, sim_device=str(env.env.device))
        agent = self._make_agent(env)
        num_iterations = self._rlcfg.trainer.num_learning_iterations
        if self._resume_from:
            ckpt = torch.load(self._resume_from, map_location=agent.device, weights_only=False)
            agent.load_state_dict(ckpt, load_optimizers=True)
        training_log = TrainingLogger(
            run_dir,
            self._context.metrics,
            interval=self._context.logging.interval,
            live_only_prefixes=("sys/",),
            initial_iteration=agent.global_step,
            initial_env_steps=agent.global_step * self._context.num_envs,
        )

        try:
            if self._resume_from:
                print(f"[motrix.fastsac sync] resumed from {self._resume_from} at global_step={agent.global_step}")
                training_log.event(
                    "resumed",
                    iteration=agent.global_step,
                    data={"path": str(self._resume_from), "global_step": agent.global_step},
                )
                if agent.global_step >= num_iterations:
                    print(
                        f"[motrix.fastsac sync] WARNING: checkpoint global_step ({agent.global_step}) >= target "
                        f"iters ({num_iterations}); nothing to do. Increase trainer iterations in the RL config to "
                        "train further."
                    )

            print(
                f"[motrix.fastsac sync] training '{self._env_name}' on {agent.device} "
                f"num_envs={env.num_envs} iters={num_iterations} (from {agent.global_step})"
            )
            training_log.event("run_started", iteration=agent.global_step, data={})

            def _record_periodic_checkpoint(path) -> None:
                # Record each periodic checkpoint as the latest resumable training
                # state so an interrupted run can still be resumed / played from the
                # manifest, not just after train() completes.
                checkpoints.record_checkpoint_artifact(
                    run_dir,
                    checkpoints.LATEST_TRAINING_STATE,
                    path,
                    checkpoints.TRAINING_STATE,
                    checkpoint_format=self._context.checkpoint_format,
                )

            self._run_loop(
                agent,
                env,
                training_log,
                obs=obs,
                critic_obs=critic_obs,
                num_iterations=num_iterations,
                save_interval=self._context.checkpoint.interval,
                record_checkpoint=_record_periodic_checkpoint,
            )

            ckpt_path = checkpoints.final_checkpoint_path(self._context.checkpoint_format, run_dir)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(agent.state_dict(), ckpt_path)
            checkpoints.record_checkpoint_artifact(
                run_dir,
                checkpoints.LATEST_TRAINING_STATE,
                ckpt_path,
                checkpoints.TRAINING_STATE,
                checkpoint_format=self._context.checkpoint_format,
            )
            checkpoints.record_checkpoint_artifact(
                run_dir,
                checkpoints.BEST_POLICY,
                ckpt_path,
                checkpoints.POLICY,
                checkpoint_format=self._context.checkpoint_format,
            )
            print(f"[motrix.fastsac sync] saved checkpoint to {ckpt_path}")
            training_log.event("checkpoint_saved", iteration=training_log.iteration, data={"path": str(ckpt_path)})
        finally:
            # Close on failure too, so buffered TensorBoard events are flushed.
            training_log.close()

    # -------------------------------------------------------- sync train loop
    def _run_loop(
        self,
        agent: FastSacAgent,
        env: FastSacEnvWrap,
        training_log: TrainingLogger,
        *,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        num_iterations: int,
        save_interval: int,
        record_checkpoint,
    ) -> None:
        """Synchronous collect-then-train loop.

        Mirrors the structure of the async trainer (:func:`motrix_rl_builtin.fastsac.
        async_impl.worker.run_*_process`) but without cross-process plumbing:
        a single process alternates a collector phase (env.step + replay buffer
        write) and a learner phase (``num_updates`` gradient steps on a sampled
        batch), sharing the same GPU.

        The agent exposes the primitives (``act`` / ``update`` / ``rb`` /
        ``state_dict`` / ``set_train_mode``); this method owns the orchestration:
        warmup, episode bookkeeping, panel emit, tensorboard logging and
        periodic checkpointing.
        """
        cfg = agent.cfg
        device = agent.device
        agent.set_train_mode()

        episode_stats = EpisodeStatsTracker(num_envs=agent.num_envs, device=device)
        reward_terms = TensorMetricWindow({}, default_reduction="mean")
        env_metrics: dict[str, float | torch.Tensor] = {}
        # Reuse the logging interval as the default observation publication cadence.
        # This schedule only drains device observations; sinks own output cadence.
        observation_schedule = IterationLogSchedule(self._context.logging.interval, initial_iteration=agent.global_step)
        timing = TimingWindow()
        session = TrainingPanelSession.open(title=f"{self._env_name}/motrix.fastsac")
        panel = session.metrics_panel(
            total_iterations=num_iterations,
            initial_iteration=training_log.iteration,
            initial_env_steps=training_log.env_steps,
            reductions=training_log.reductions,
            default_reduction=training_log.default_reduction,
        )
        metrics = TrainingMetrics(
            [training_log, panel],
            initial_iteration=training_log.iteration,
            initial_env_steps=training_log.env_steps,
            system_sink=training_log,
        )

        # `local` counts steps since this loop started; it gates the
        # warmup / learning_starts so a resumed run (global_step > 0) still
        # re-fills the (empty) replay buffer before training.
        # On a fresh start we use random actions during warmup (exploration). On
        # resume we already have a trained policy, so warm up WITH the policy:
        # this re-fills the buffer with good on-policy data and avoids perturbing
        # the loaded policy (random warmup caused a large transient return drop).
        is_resume = agent.global_step > 0
        local = 0
        try:
            while agent.global_step < num_iterations:
                # ---------------- collector phase: decision + env.step + buffer write + bookkeeping
                t0 = time.perf_counter()
                warming = local < cfg.learning_starts
                warmup_done = cfg.learning_starts > 0 and local == cfg.learning_starts
                if warming and not is_resume:
                    actions = torch.empty(agent.num_envs, agent.act_dim, device=device).uniform_(-1.0, 1.0)
                    actions = actions * agent.actor.action_scale + agent.actor.action_bias
                else:
                    actions = agent.act(obs, deterministic=False)

                frame = env.stage_frames(obs, critic_obs)
                result = env.step(actions)
                next_obs, next_critic_obs = result.obs, result.critic_obs
                rewards, terminated, truncated = result.reward, result.terminated, result.truncated

                agent.rb.extend(
                    frame.policy, frame.value_or_policy, actions, rewards, terminated.long(), truncated.long()
                )
                if agent.rb._final_slot is not None:
                    final = env.final_frames(result)
                    if final is not None:
                        agent.rb.write_final(
                            final.env_ids, agent.rb.ptr - 1, final.obs.policy, final.obs.value_or_policy
                        )

                episode_stats.record_step(rewards, terminated | truncated)
                for name, value in result.info.get("Reward", {}).items():
                    reward_terms.record(name, value.detach().float().mean())
                env_metrics = dict(result.info.get("metrics", {}))
                obs = next_obs
                critic_obs = next_critic_obs
                collect_s = time.perf_counter() - t0

                # ---------------- learner phase: num_updates gradient steps on a sampled batch
                learn_s = 0.0
                if not warming:
                    t1 = time.perf_counter()
                    agent.update(cfg.num_updates)
                    learn_s = time.perf_counter() - t1

                # Both phases use completed batches as their denominator, including
                # explicit zero learner time for warmup batches.
                timing.record(
                    TimingReport((TimingScope("collector", collect_s, 1), TimingScope("learner", learn_s, 1)))
                )
                metrics.record_timings(
                    TimingReport((TimingScope("collector", collect_s, 1), TimingScope("learner", learn_s, 1)))
                )
                local += 1
                agent.global_step += 1
                metrics.advance(env_steps=agent.num_envs)
                final_step = agent.global_step >= num_iterations
                scalars = {"learner/replay_warming": float(warming)}
                if observation_schedule.due(agent.global_step) or final_step:
                    episodes = episode_stats.snapshot()
                    timings = timing.snapshot()
                    collector = CollectorStats(
                        collector_id=0,
                        episodes=episodes.episodes,
                        mean_return=episodes.mean_return,
                        mean_episode_length=episodes.mean_episode_length,
                        reward_terms=reward_terms.stats_and_reset(),
                        env_metrics=scalar_metrics_to_host(env_metrics),
                        diagnostics={},
                        timings=timings,
                    )
                    scalars = metric_values(
                        warming=warming,
                        collector=collector,
                        reward_mean=float(rewards.mean()),
                        buffer_size=agent.rb.num_stored * agent.num_envs,
                        buffer_capacity=agent.rb.buffer_size * agent.num_envs,
                        collect_s=timings.roots[0].total_s,
                        learn_s=timings.roots[1].total_s,
                        train=agent.window_metrics.stats_and_reset() if not warming else None,
                    )
                    timing.clear()
                    observation_schedule.mark_logged(agent.global_step)
                metrics.record(scalars)
                if warmup_done:
                    metrics.event("warmup_done")
                metrics.flush(force=final_step)

                if save_interval > 0 and self._context.checkpoint_dir is not None and agent.global_step > 0:
                    if agent.global_step % save_interval == 0 and not final_step:
                        path = Path(self._context.checkpoint_dir) / f"model_{agent.global_step:07d}.pt"
                        torch.save(agent.state_dict(), path)
                        record_checkpoint(path)
                        metrics.checkpoint(str(path))

        finally:
            session.close()

    # ------------------------------------------------------------------ play
    def play(self, policy: str) -> None:
        self._set_seed(self._context.seed)
        env = self._make_env(
            self._context.play_num_envs,
            render=self._render,
            mode="play",
        )
        obs, _ = env.reset()
        agent = self._make_agent(env)
        ckpt = torch.load(policy, map_location=agent.device, weights_only=False)
        agent.load_state_dict(ckpt)
        agent.actor.eval()
        if hasattr(agent.obs_normalizer, "eval"):
            agent.obs_normalizer.eval()

        try:
            while True:
                actions = agent.act(obs, deterministic=True)
                obs = env.step(actions).obs
                if env.render() is False:
                    break
        finally:
            env.close()
