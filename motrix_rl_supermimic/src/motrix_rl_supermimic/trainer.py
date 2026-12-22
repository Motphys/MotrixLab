# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Async trainer: spawn the physics collector, run the learner on this process.

The collector owns real physics and policy inference. The
learner ingests available transition spans up to the configured block size,
updates replay and normalizers, then spends update credit on world-model and
imagination updates. Policy snapshots travel back through the inference-bundle weight
channel (live weights plus normalizers). The learner-side task is built
without a second physics instance via ``assemble_task`` on the learner device.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import time
from contextlib import ExitStack
from dataclasses import replace
from queue import Empty

import torch

from motrix_env_core.perf import Perf
from motrix_env_core.renderer import create_renderer
from motrix_env_core.sim.device import execution_device_context
from motrix_rl import checkpoints, runs
from motrix_rl.console.boot import BootWorker
from motrix_rl.console.panel import TrainingPanelSession
from motrix_rl.contracts import TrainerBase, TrainerContext
from motrix_rl.device import index_cuda_device, resolve_training_device
from motrix_rl.log.metric_buffer import env_metric_values
from motrix_rl.log.perf_timing import timing_scope_from_perf
from motrix_rl.log.python_logging import scoped_file_logging
from motrix_rl.log.timing import TimingReport
from motrix_rl.log.training_logger import TrainingLogger
from motrix_rl.log.training_metrics import TrainingMetrics
from motrix_rl.numa import gpu_numa_node
from motrix_rl.topology import same_cuda_device
from motrix_rl.transport.gpu_ipc_ring import GpuIpcTransitionRing
from motrix_rl.transport.inference_bundle import InferenceBundleSpec, ModuleSection, NormalizerSection
from motrix_rl.transport.ring import HostTransitionRing, RingCursors
from motrix_rl.transport.weight_channel import GpuIpcWeightSender, HostWeightSender, WeightChannelShared
from motrix_rl.worker import WorkerHandle, WorkerPlacement, WorkerRuntime
from motrix_rl_supermimic.collector import CollectorReport, CollectorStartup, CollectorWorker
from motrix_rl_supermimic.collector_history import CollectorHistory
from motrix_rl_supermimic.config import SuperMimicCfg
from motrix_rl_supermimic.env import SuperMimicEnv, SuperMimicEnvCfg
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.learner import Learner
from motrix_rl_supermimic.networks import NormStatsView, resolve_amp_dtype
from motrix_rl_supermimic.perception import sensor_history
from motrix_rl_supermimic.randomness import derive_seed, model_initialization, resolve_seed
from motrix_rl_supermimic.replay import transition_schema
from motrix_rl_supermimic.scheduling import UpdateCredit
from motrix_rl_supermimic.transitions import Transitions
from motrix_rl_supermimic.transport import EncoderPublication, GpuRingConnection, release_reads


class SuperMimicTrainer(TrainerBase):
    def __init__(self, *, context: TrainerContext[SuperMimicCfg]) -> None:
        self._context = context
        self._rlcfg = context.rl_cfg
        self._env_spec = context.resolve_env()

    def _device(self) -> torch.device:
        sim_device = torch.device(self._env_spec.sim_device)
        return index_cuda_device(resolve_training_device(sim_device, self._rlcfg.device))

    def train(self) -> None:
        context = self._context
        cfg = self._rlcfg
        t, col = cfg.trainer, cfg.collector
        device_t = self._device()
        device = str(device_t)
        with ExitStack() as resources:
            session = TrainingPanelSession.open(title=f"{context.env_name}/motrix.supermimic", screen=True)
            resources.callback(session.close)
            log_dir = context.run_dir / "logs"
            collector_log = log_dir / "collector.log"
            resources.enter_context(scoped_file_logging("motrix_rl_supermimic", log_dir / "learner.log"))
            boot = session.boot_panel(
                (
                    BootWorker("collector", collector_log),
                    BootWorker("learner", log_dir / "learner.log"),
                )
            )
            boot.message("building learner")
            try:
                checkpoint = (
                    torch.load(context.resume_from, map_location=device, weights_only=False)
                    if context.resume_from
                    else None
                )
                # Older persisted checkpoints predate root-seed metadata and retain
                # their CLI-seed fallback. Resolve before any reference/model factory.
                root_seed = (
                    checkpoint["root_seed"]
                    if checkpoint is not None and "root_seed" in checkpoint
                    else resolve_seed(context.seed)
                )
                # Replay, augmentation and learner noise intentionally share this
                # process default stream; model construction does not consume it.
                torch.manual_seed(derive_seed(root_seed, "learner"))

                env_cfg = self._env_spec.env_cfg
                if not isinstance(env_cfg, SuperMimicEnvCfg):
                    raise TypeError("SuperMimic requires a Manager task configuration inheriting SuperMimicEnvCfg")
                collection_cfg = env_cfg.for_collection()
                task = ImaginedTask(env_cfg.for_imagined(), device)
                learner = Learner(
                    cfg, task, context.num_envs, float(env_cfg.ctrl_dt), device, context.checkpoint_dir, seed=root_seed
                )
                if checkpoint is not None:
                    learner.load_checkpoint(checkpoint)
                logging.getLogger(__name__).info(
                    "SuperMimic root seed: %d; collector/environment/exploration start fresh (warm resume)",
                    learner.root_seed,
                )
                sim_device = index_cuda_device(torch.device(self._env_spec.sim_device))
                collector_dev = torch.device(col.policy_device)
                if collector_dev.type == "cuda" and not torch.cuda.is_available():
                    raise ValueError("collector.policy_device requires CUDA, but CUDA is unavailable")
                if collector_dev.type == "cuda" and collector_dev.index is None:
                    collector_dev = sim_device if sim_device.type == "cuda" else torch.device("cuda:0")
                weight_ipc = same_cuda_device(device_t, collector_dev)
                transition_ipc = same_cuda_device(device_t, sim_device) if sim_device.type == "cuda" else weight_ipc
                # Place the collector's spawn-time and runtime allocations on its
                # inference GPU's local NUMA node; None keeps the OS default.
                collector_node = (
                    gpu_numa_node(collector_dev.index, runtime="hip" if torch.version.hip else "cuda")
                    if collector_dev.type == "cuda"
                    else None
                )
                modules = {"policy": learner.pi}
                publication = None
                if learner.perception is not None:
                    publication = EncoderPublication(learner.perception.encoder)
                    modules.update(publication.modules)
                norms = learner.pi.normalizers()
                normalizers = {k: NormStatsView(norm) for k, norm in norms.items()}
                bundle_spec = InferenceBundleSpec(
                    modules=tuple(
                        ModuleSection(name, sum(p.numel() for p in policy.parameters()))
                        for name, policy in modules.items()
                    ),
                    normalizers=tuple(NormalizerSection(k, norm.mean.numel()) for k, norm in norms.items()),
                )
                shared = WeightChannelShared(bundle_spec)
                sender = GpuIpcWeightSender(shared, device_t) if weight_ipc else HostWeightSender(shared)

                def publish_weights() -> None:
                    if publication is not None:
                        publication.prepare()
                    sender.publish(modules, normalizers)

                publish_weights()
                boot.mark_ready("learner")

                ctx = mp.get_context("spawn")
                stop = ctx.Event()
                startup_rx, startup_tx = ctx.Pipe()
                resources.callback(startup_rx.close)
                resources.callback(startup_tx.close)
                timings_queue = ctx.Queue(maxsize=col.queue_blocks)
                resources.callback(timings_queue.join_thread)
                resources.callback(timings_queue.close)
                collector = CollectorWorker(
                    env_spec=replace(self._env_spec, env_cfg=collection_cfg, requested_sim_device=str(sim_device)),
                    num_envs=context.num_envs,
                    seed=learner.root_seed,
                    action_noise=t.action_noise,
                    action_limit=20.0,
                    block_steps=col.block_steps,
                    agent=cfg.agent,
                    policy_input_spec=task.heads.observation_spec.policy,
                    policy_device=str(collector_dev),
                    weight_shared=shared,
                    weight_params=sender.params,
                    stop=stop,
                    startup=startup_tx,
                    timings=timings_queue,
                    amp_dtype=resolve_amp_dtype(t.amp),
                )
                credit = UpdateCredit(t.utd, max(t.warmup_steps, t.wm_window))
                started = time.monotonic()
                return_blocks: list[torch.Tensor] = []
                training_log = TrainingLogger(
                    context.run_dir,
                    context.metrics,
                    interval=context.logging.interval,
                    initial_iteration=learner.iteration,
                    initial_env_steps=learner.sim_steps,
                )
                resources.callback(training_log.close)
                worker: WorkerHandle | None = None
                metrics: TrainingMetrics | None = None
                try:
                    boot.message("initializing collector")
                    with self.collector_startup(
                        collector,
                        ctx,
                        resources=resources,
                        learner_device=device_t,
                        scheduling=context.cpu_scheduling,
                        name="supermimic-collector",
                        placement=WorkerPlacement(numa_node=collector_node),
                        runtime=WorkerRuntime(log_path=collector_log),
                    ) as worker:
                        startup_tx.close()
                        while not startup_rx.poll(0.05):
                            boot.refresh()
                            worker.check()
                            if not worker.is_alive:
                                raise RuntimeError("Collector exited before startup metadata")
                            if time.monotonic() - started > col.worker_timeout:
                                raise TimeoutError(f"No collector startup metadata for {col.worker_timeout}s")
                        try:
                            metadata: CollectorStartup = startup_rx.recv()
                        except EOFError:
                            # Collector cleanup closes startup before Worker publishes its failure.
                            worker.join(timeout=col.worker_timeout)
                            worker.check()
                            raise
                        boot.mark_ready("collector")
                        if context.run is not None:
                            runs.annotate_run(context.run_dir, sim_device=str(sim_device))
                        schema = metadata.schema
                        observation_spec = metadata.env_observation_spec
                        action_space = metadata.action_space
                        if action_space.shape != task.heads.action_space.shape:
                            raise ValueError("Real and imagined action dimensions must match")
                        if (
                            observation_spec["goal"].space.shape != task.heads.observation_spec["goal"].space.shape
                            or observation_spec["goal"].history_length
                            != task.heads.observation_spec["goal"].history_length
                        ):
                            raise ValueError("Real and imagined goal observation specifications must match")
                        expected_schema = transition_schema(
                            state_dim=task.world_state.size,
                            context_dim=task.world_context.size,
                            action_dim=task.heads.action_dim,
                            perception=task.perception,
                        )
                        if schema.fields != expected_schema.fields:
                            raise ValueError("Real and imagined transition schemas must match")
                        if transition_ipc:
                            cursors = RingCursors()
                            slots = torch.zeros(
                                (col.queue_blocks, context.num_envs, schema.feature_width),
                                dtype=torch.float32,
                                device=device_t,
                            )
                            ring = GpuIpcTransitionRing(cursors, slots, schema, col.queue_blocks, context.num_envs)
                            startup_rx.send(GpuRingConnection(schema, slots, cursors))
                        else:
                            ring = HostTransitionRing(schema, col.queue_blocks, context.num_envs)
                            startup_rx.send(ring)
                        boot.start()
                        panel = session.metrics_panel(
                            total_iterations=t.iterations,
                            initial_iteration=learner.iteration,
                            initial_env_steps=learner.sim_steps,
                        )
                        metrics = TrainingMetrics(
                            [training_log, panel],
                            initial_iteration=learner.iteration,
                            initial_env_steps=learner.sim_steps,
                            system_sink=training_log,
                        )
                    metrics.start()
                    last_observation: float | None = None
                    last_received = time.monotonic()
                    last_valid_received = last_received
                    perf = Perf(enabled=True)
                    while learner.iteration < t.iterations:
                        # One host-wall root per consumed span, including idle polls.
                        # Context managers close every active scope on failure too.
                        with perf.scope("learner"):
                            with perf.scope("wait"):
                                while True:
                                    worker.check()
                                    if ring.has_next():
                                        break
                                    if time.monotonic() - last_received > col.worker_timeout:
                                        raise TimeoutError(f"No collector block for {col.worker_timeout}s")
                                    metrics.flush()
                                    time.sleep(0.001)
                            last_received = time.monotonic()
                            with perf.scope("ingest"):
                                count, views = ring.read_span()
                                take = min(count, col.block_steps)
                                # Every successfully published slot has one FIFO report.
                                # A full queue implies reports are available to consume;
                                # receive exactly this span, then ingest and release it.
                                reports: list[CollectorReport] = []
                                for _ in range(take):
                                    try:
                                        reports.append(timings_queue.get(timeout=col.worker_timeout))
                                    except Empty as exc:
                                        worker.check()
                                        raise TimeoutError(
                                            "Missing SuperMimic collector report for published transition"
                                        ) from exc
                                rewards = []
                                staged_release = learner.perception is not None
                                for step, report in enumerate(reports):
                                    count = (
                                        context.num_envs if report.valid_env_ids is None else len(report.valid_env_ids)
                                    )
                                    # Decode only valid packed rows; transport padding is
                                    # never exposed as a transition or normalization input.
                                    transitions = Transitions.from_dict(
                                        {
                                            field.name: views[field.name][step, :count]
                                            .reshape(count, *field.per_env_shape)
                                            .to(dtype=field.dtype)
                                            for field in schema.fields
                                        }
                                    )

                                    rewards.append(
                                        learner.ingest_step(
                                            transitions,
                                            env_ids=report.valid_env_ids,
                                            on_copied=(lambda: ring.commit_reads(1)) if staged_release else None,
                                        )
                                    )
                                span_reward = torch.stack(rewards).mean()
                                if any(report.valid_env_ids is None or report.valid_env_ids for report in reports):
                                    last_valid_received = time.monotonic()
                                    return_blocks.append(span_reward)
                                elif time.monotonic() - last_valid_received > col.worker_timeout:
                                    raise TimeoutError(f"No valid collector transitions for {col.worker_timeout}s")
                                if not staged_release:
                                    ring.commit_reads(take)
                                credit.receive(take)
                                # Let the collector refill completed slots during long visual updates.
                                if credit.available and learner.perception is not None:
                                    release_reads(ring)
                                metrics.advance(iterations=0, env_steps=learner.sim_steps - metrics.env_steps)
                                for report in reports:
                                    metrics.record_episodes(
                                        report.completed_episodes.returns, report.completed_episodes.lengths
                                    )
                                    metrics.record_timings(report.timings)
                                    metrics.record(env_metric_values(report.env_metrics, gauge_prefix="env/"))
                                    metrics.record(
                                        {f"reward/{name}": value for name, value in report.reward_terms.items()}
                                    )
                            while (
                                credit.available
                                and learner.iteration < t.iterations
                                and learner.buffer.window_start_count(t.wm_window) > 0
                            ):
                                with perf.scope("update"):
                                    worker.check()
                                    with perf.scope("optimize"):
                                        wm_loss, policy_row = learner.train_iteration()
                                    credit.consume()
                                    metrics.advance(env_steps=0)
                                    if learner.iteration % col.snapshot_every == 0:
                                        with perf.scope("weight_publish"):
                                            publish_weights()
                                    if learner.iteration % t.log_every == 0:
                                        # One-shot policy-lr decay trigger at log cadence on
                                        # the mean normalized training return of the interval.
                                        aggregated = float(torch.stack(return_blocks).mean()) if return_blocks else 0.0
                                        return_blocks.clear()
                                        from motrix_rl_supermimic.optim import trigger_decay

                                        learner.decay_at = trigger_decay(
                                            t, learner.iteration, aggregated, learner.decay_at
                                        )
                                    # Observation cadence is independent of redraws while waiting
                                    # for collector data; an idle refresh must not postpone losses.
                                    observe_now = time.monotonic()
                                    if (
                                        last_observation is None
                                        or observe_now - last_observation >= session.interval_seconds
                                        or training_log.due()
                                        or learner.iteration % t.log_every == 0
                                        or learner.iteration == t.iterations
                                    ):
                                        metrics.record(
                                            {
                                                "train/wm_loss": float(wm_loss),
                                                "collector/env_steps": float(learner.sim_steps),
                                                "reward/sim_reward": float(span_reward),
                                                "train/policy_loss": float(policy_row[0]),
                                                "train/value_loss": float(policy_row[1]),
                                                "imagination/reward": float(policy_row[2]),
                                                "imagination/survival": float(learner._last_imag_survival),
                                                "train/nonfinite_actor": float(learner._nonfinite_actor),
                                                "train/grad_norm": float(policy_row[3]),
                                                "train/policy_lr": learner.opt_pi.param_groups[0]["lr"],
                                                "collector/snapshots_published": float(sender.version),
                                                "collector/ring_backlog": float(ring.size()),
                                                "run/wall_s": time.monotonic() - started,
                                            }
                                        )
                                        last_observation = time.monotonic()
                                    if learner.iteration % t.ckpt_every == 0 or learner.iteration == t.iterations:
                                        state_path, ema_path = learner.save(time.monotonic() - started)
                                        checkpoints.record_checkpoint_artifact(
                                            context.run_dir,
                                            checkpoints.LATEST_TRAINING_STATE,
                                            state_path,
                                            checkpoints.TRAINING_STATE,
                                        )
                                        if ema_path is not None:
                                            checkpoints.record_checkpoint_artifact(
                                                context.run_dir, checkpoints.BEST_POLICY, ema_path, checkpoints.POLICY
                                            )
                                        metrics.checkpoint(str(state_path))
                                    metrics.flush()
                        # Snapshot/reset only after the complete tree has closed.
                        metrics.record_timings(
                            TimingReport(tuple(timing_scope_from_perf(node) for node in perf.snapshot()))
                        )
                        perf.reset()
                        # Leave this flush outside both the closed and next cycle.
                        metrics.flush()
                finally:
                    stop.set()
                    try:
                        if worker is not None:
                            worker.join(timeout=10.0)
                            if worker.is_alive:
                                worker.terminate()
                                worker.join(timeout=5.0)
                            if worker.is_alive:
                                worker.kill()
                                worker.join()
                            worker.close()
                    finally:
                        if metrics is not None:
                            metrics.flush(force=True)
            except BaseException:
                logging.getLogger(__name__).exception("SuperMimic learner failed")
                raise

    def play(self, policy: str) -> None:
        cfg = self._rlcfg
        env_cfg = self._env_spec.env_cfg
        if not isinstance(env_cfg, SuperMimicEnvCfg):
            raise TypeError("SuperMimic requires a Manager task configuration inheriting SuperMimicEnvCfg")
        device = self._device()
        checkpoint = torch.load(policy, map_location=device, weights_only=False)
        env_cfg = env_cfg.for_checkpoint(checkpoint)
        agent = cfg.agent
        render = self._context.render
        env = replace(self._env_spec, env_cfg=env_cfg).make(
            num_envs=self._context.play_num_envs,
            mode="play",
            seed=self._context.seed,
            headless=render.headless if render else False,
            record=render.record if render else None,
        )
        with env.device_context():
            if not isinstance(env, SuperMimicEnv):
                raise TypeError("SuperMimic requires an environment inheriting SuperMimicEnv")
            env.reset()
            observation_spec = env.observation_spec
            obs_dim = observation_spec.policy.frame_space.shape[0]
            action_dim = env.action_space.shape[0]
            goal_dim = observation_spec["goal"].space.shape[0]
            if checkpoint["goal_frames"] != env.cfg.goal_frames:
                raise ValueError(
                    f"Checkpoint goal_frames={checkpoint['goal_frames']} "
                    f"does not match task goal_frames={env.cfg.goal_frames}"
                )
            root_seed = checkpoint["root_seed"] if "root_seed" in checkpoint else resolve_seed(self._context.seed)
            encoder = None
            sensors = env.cfg.perception
            inference_fields = sensors.inference_layout if sensors is not None else ()
            if sensors is not None:
                with torch.device("cpu"), model_initialization(derive_seed(root_seed, "model/perception")):
                    encoder = sensors.build_model(agent.perception_latent_dim).encoder.to(device).eval()
                encoder.load_state_dict(checkpoint["perception_encoder"])
            with torch.device("cpu"), model_initialization(derive_seed(root_seed, "model/policy")):
                pi = env.cfg.build_policy(
                    agent, observation_spec.policy, goal_dim, action_dim, resolve_amp_dtype(cfg.trainer.amp)
                )
            pi = pi.to(device)
            pi.load_state_dict(checkpoint["pi"])
            pi.eval()
            bound_action = env.cfg.build_action_clamp(env.action_space, device)
            result = env.state
            renderer = create_renderer(env, self._context.render)
            cache_play_latents = encoder is not None and encoder.history_mode == "all" and encoder.framewise_history
            play_latent_history: CollectorHistory | None = None
            previous_done: torch.Tensor | None = None
            try:
                with torch.inference_mode():
                    while True:
                        obs = (
                            result.obs["policy"]
                            .to(device)
                            .reshape(env.num_envs, observation_spec.policy.history_length, obs_dim)
                        )
                        with execution_device_context(device):
                            latent = None
                            if encoder is not None:
                                raw = sensor_history(result.obs.groups, inference_fields)
                                raw = {f.name: raw[f.name].to(device, dtype=f.dtype) for f in inference_fields}
                                if cache_play_latents:
                                    if play_latent_history is None:
                                        play_latent_history = CollectorHistory(encoder(raw))
                                    else:
                                        assert previous_done is not None
                                        latest = {k: v[:, -1] for k, v in raw.items()}
                                        play_latent_history.append(encoder(latest), previous_done)
                                    latent = play_latent_history.window
                                else:
                                    latent = encoder.encode_history(raw)
                            goal = result.obs["goal"].to(device)
                            actions = bound_action(pi(obs, goal, latent=latent))
                        result = env.step(actions.to(env.device))
                        previous_done = result.done.to(device)
                        if renderer is not None and renderer.render() is False:
                            break
                        if not (self._context.render and self._context.render.record):
                            time.sleep(env.cfg.ctrl_dt)
            finally:
                if renderer is not None:
                    renderer.close()
