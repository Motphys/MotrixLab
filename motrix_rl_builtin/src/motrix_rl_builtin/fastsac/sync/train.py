# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import random
import time
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import torch

from motrix_env_core.sim.device import execution_device_context
from motrix_rl import checkpoints, runs
from motrix_rl.console import TrainingPanelSession
from motrix_rl.contracts import TrainerBase, TrainerContext
from motrix_rl.device import index_cuda_device, resolve_training_device
from motrix_rl.log.collector_metrics import CollectorMetrics
from motrix_rl.log.collector_stats import CollectorStats
from motrix_rl.log.metric_buffer import env_metric_values
from motrix_rl.log.schedule import IterationLogSchedule
from motrix_rl.log.timing import TimingReport, TimingScope, TimingWindow
from motrix_rl.log.training_logger import TrainingLogger
from motrix_rl.log.training_metrics import TrainingMetrics
from motrix_rl_builtin.fastsac.agent import FastSacAgent
from motrix_rl_builtin.fastsac.config import FastSacCfg
from motrix_rl_builtin.fastsac.play import play_policy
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
    def _make_agent(self, env: FastSacEnvWrap) -> FastSacAgent:
        inner = env.env
        obs_dim = inner.observation_spec.policy.space.shape[-1]
        critic_obs_dim = inner.observation_spec.value_or_policy.space.shape[-1]
        act_dim = inner.action_space.shape[-1]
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
            device=env.device,
            action_scale=action_scale,
            action_bias=action_bias,
            observation_spec=env.observation_spec,
        )

    def _set_seed(self, seed: int | None) -> None:
        if seed is None:
            return
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _checkpoint_payload(agent: FastSacAgent, env: FastSacEnvWrap) -> dict:
        return {**agent.state_dict(), **checkpoints.env_progress_state(env.env)}

    # ------------------------------------------------------------------ train
    def train(self) -> None:
        self._set_seed(self._context.seed)

        if self._context.logging.backend != "tensorboard":
            raise ValueError("FastSAC supports only the 'tensorboard' logging backend.")

        device = index_cuda_device(resolve_training_device(torch.device(self._env_spec.sim_device), self._rlcfg.device))
        resume_ckpt = (
            torch.load(self._resume_from, map_location=device, weights_only=False) if self._resume_from else None
        )
        restored_common_steps: int | None = None
        with ExitStack() as resources:
            raw = self._env_spec.make(
                num_envs=self._context.num_envs,
                seed=self._context.seed,
                headless=self._render.headless if self._render else False,
                record=self._render.record if self._render else None,
            )
            with raw.device_context():
                if resume_ckpt is not None:
                    restored_common_steps = checkpoints.restore_env_progress(
                        resume_ckpt,
                        raw,
                        source=self._resume_from,
                    )
                env = resources.enter_context(closing(FastSacEnvWrap(raw, device, render=self._render)))
                obs, critic_obs = env.reset()
            self._train(
                env,
                obs,
                critic_obs,
                resume_ckpt=resume_ckpt,
                restored_common_steps=restored_common_steps,
            )

    def _train(
        self,
        env: FastSacEnvWrap,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        *,
        resume_ckpt: dict | None = None,
        restored_common_steps: int | None = None,
    ) -> None:
        run_dir = self._context.run_dir
        if self._context.run is not None:
            runs.annotate_run(run_dir, sim_device=str(env.env.device))
        agent = self._make_agent(env)
        num_iterations = self._rlcfg.trainer.num_learning_iterations
        if self._resume_from:
            ckpt = (
                resume_ckpt
                if resume_ckpt is not None
                else torch.load(self._resume_from, map_location=agent.device, weights_only=False)
            )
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
                common_steps_label = restored_common_steps if restored_common_steps is not None else 0
                print(
                    f"[motrix.fastsac sync] resumed from {self._resume_from} "
                    f"at global_step={agent.global_step}, env_common_steps={common_steps_label}"
                )
                if restored_common_steps is None:
                    print(
                        f"[motrix.fastsac sync] WARNING: checkpoint {self._resume_from} does not record "
                        f"'{checkpoints.ENV_COMMON_STEPS_KEY}'; environment common_steps starts from 0."
                    )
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
            torch.save(self._checkpoint_payload(agent, env), ckpt_path)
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

        collector_metrics = CollectorMetrics(num_envs=agent.num_envs, device=device)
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
                    with execution_device_context(device):
                        actions = agent.act(obs, deterministic=False)

                frame = env.stage_frames(obs, critic_obs)
                with env.env.device_context():
                    result = env.step(actions)
                collector_metrics.record_step(
                    reward=result.reward,
                    done=result.terminated | result.truncated,
                    reward_terms=result.info.get("Reward", {}),
                    episode_metrics=result.episode_metrics,
                )
                next_obs, next_critic_obs = result.obs, result.critic_obs
                rewards, terminated, truncated = result.reward, result.terminated, result.truncated

                agent.rb.extend(
                    frame.policy, frame.value_or_policy, actions, rewards, terminated.long(), truncated.long()
                )

                obs = next_obs
                critic_obs = next_critic_obs
                collect_s = time.perf_counter() - t0

                # ---------------- learner phase: num_updates gradient steps on a sampled batch
                learn_s = 0.0
                if not warming:
                    t1 = time.perf_counter()
                    with execution_device_context(device):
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
                    episodes = collector_metrics.snapshot_episodes()
                    timings = timing.snapshot()
                    collector = CollectorStats(
                        collector_id=0,
                        episodes=episodes.episodes,
                        mean_return=episodes.mean_return,
                        mean_episode_length=episodes.mean_episode_length,
                        reward_terms=collector_metrics.collect_reward_terms(),
                        env_metrics=collector_metrics.collect_env(env.env.state.process_metrics()),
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
                    metrics.record(env_metric_values(collector.env_metrics, gauge_prefix="env/"))
                    timing.clear()
                    observation_schedule.mark_logged(agent.global_step)
                metrics.record(scalars)
                if warmup_done:
                    metrics.event("warmup_done")
                metrics.flush(force=final_step)

                if save_interval > 0 and self._context.checkpoint_dir is not None and agent.global_step > 0:
                    if agent.global_step % save_interval == 0 and not final_step:
                        path = Path(self._context.checkpoint_dir) / f"model_{agent.global_step:07d}.pt"
                        torch.save(self._checkpoint_payload(agent, env), path)
                        record_checkpoint(path)
                        metrics.checkpoint(str(path))

        finally:
            session.close()

    # ------------------------------------------------------------------ play
    def play(self, policy: str) -> None:
        self._set_seed(self._context.seed)
        play_policy(self._env_spec, self._context, self._make_agent, policy)
