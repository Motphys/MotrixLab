# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Single-collector asynchronous APPO orchestration and warm checkpoints."""

from __future__ import annotations

import logging
import multiprocessing as mp
import random
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path
from queue import Empty

import numpy as np
import torch

from motrix_env_core.renderer import create_renderer
from motrix_env_core.rl.env import ArrayRLEnv
from motrix_env_core.sim.device import execution_device_context
from motrix_rl import checkpoints, runs
from motrix_rl.console.boot import BootWorker
from motrix_rl.console.panel import TrainingPanelSession
from motrix_rl.contracts import TrainerBase, TrainerContext
from motrix_rl.device import index_cuda_device, resolve_training_device
from motrix_rl.log.metric_buffer import env_metric_values
from motrix_rl.log.python_logging import scoped_file_logging
from motrix_rl.log.training_logger import TrainingLogger
from motrix_rl.log.training_metrics import TrainingMetrics
from motrix_rl.transport.ring import HostTransitionRing, RingCursors
from motrix_rl.transport.weight_channel import (
    GpuIpcWeightSender,
    HostWeightSender,
    WeightChannelShared,
)
from motrix_rl.worker import WorkerHandle, WorkerRuntime
from motrix_rl_appo.collector import CollectorWorker, collector_metadata
from motrix_rl_appo.config import AppoCfg
from motrix_rl_appo.history import ChunkHistory
from motrix_rl_appo.learner import APPOLearner
from motrix_rl_appo.metrics import StageTimings, metric_values, timing_report
from motrix_rl_appo.networks import build_actor
from motrix_rl_appo.transport import (
    CollectorConnection,
    GpuRingConnection,
    chunk_schema,
    inference_spec,
    resolve_transport,
    take_chunk,
)

logger = logging.getLogger(__name__)


def resolve_execution_config(cfg: AppoCfg, device: torch.device) -> AppoCfg:
    """Keep supported requests; substitute the device's preferred execution mode."""
    if device.type in ("cpu", "mps") and cfg.algorithm.execution == "cuda_graph":
        logger.warning(
            "APPO execution fallback: cuda_graph -> compile on %s; "
            "CUDA Graph requires CUDA. Keeping fused_optimizer=%s.",
            device.type,
            cfg.algorithm.fused_optimizer,
        )
        return replace(cfg, algorithm=replace(cfg.algorithm, execution="compile"))
    return cfg


def check_worker(worker: WorkerHandle) -> None:
    worker.check()
    if not worker.is_alive:
        raise RuntimeError(f"APPO collector exited unexpectedly (exitcode={worker.exitcode})")


def wait_ready(
    worker: WorkerHandle,
    ready: Connection,
    timeout: float,
    *,
    on_wait: Callable[[], None] | None = None,
) -> None:
    started = time.monotonic()
    while not ready.poll(0.01):
        check_worker(worker)
        if on_wait is not None:
            on_wait()
        if time.monotonic() - started > timeout:
            raise TimeoutError(f"No APPO collector startup metadata for {timeout}s")


def stop_worker(worker: WorkerHandle) -> None:
    worker.join(timeout=5)
    if worker.is_alive:
        worker.terminate()
        worker.join(timeout=5)
    if worker.is_alive:
        worker.kill()
        worker.join(timeout=5)
    worker.close()


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


class AppoTrainer(TrainerBase):
    def __init__(self, *, context: TrainerContext[AppoCfg]) -> None:
        self.context = context

    def _device(self, sim_device: torch.device) -> torch.device:
        return index_cuda_device(resolve_training_device(sim_device, self.context.rl_cfg.device), 0)

    def _save(self, learner: APPOLearner, seed: int, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"learner": learner.state_dict(), "rng": rng_state(), "seed": seed, "iteration": learner.update_count}, path
        )
        checkpoints.record_checkpoint_artifact(
            self.context.run_dir,
            checkpoints.LATEST_TRAINING_STATE,
            path,
            checkpoints.TRAINING_STATE,
            checkpoint_format=self.context.checkpoint_format,
        )
        checkpoints.record_checkpoint_artifact(
            self.context.run_dir,
            checkpoints.BEST_POLICY,
            path,
            checkpoints.POLICY,
            checkpoint_format=self.context.checkpoint_format,
        )

    def train(self) -> None:
        context = self.context
        cfg = context.rl_cfg
        if context.render is not None:
            raise ValueError("APPO asynchronous training does not support render; use play instead")
        if context.logging.backend != "tensorboard":
            raise ValueError("APPO supports logging.backend=tensorboard only")
        env_spec = context.resolve_env()
        device = self._device(torch.device(env_spec.sim_device))
        cfg = resolve_execution_config(cfg, device)
        collector_device = torch.device(cfg.collector_device or str(device))
        if collector_device.type == "cuda" and collector_device.index is None:
            collector_device = device if device.type == "cuda" else torch.device("cuda:0")
        transport = resolve_transport(cfg.transition_transport, device, collector_device)
        weight_transport = resolve_transport(cfg.weight_transport, device, collector_device)
        chunk_device = collector_device if transport == "cuda_ipc" else torch.device("cpu")
        checkpoint = (
            torch.load(context.resume_from, map_location=device, weights_only=False) if context.resume_from else None
        )
        seed = (
            checkpoint["seed"]
            if checkpoint
            else (context.seed if context.seed is not None else random.randrange(2**31))
        )
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        ctx = mp.get_context("spawn")
        with ExitStack() as resources:
            session = TrainingPanelSession.open(title=f"{context.env_name}/motrix.appo", screen=True)
            resources.callback(session.close)
            log_dir = context.run_dir / "logs"
            resources.enter_context(scoped_file_logging("motrix_rl_appo", log_dir / "learner.log"))
            logger.info(
                "APPO execution requested=%s resolved=%s learner=%s collector=%s",
                context.rl_cfg.algorithm.execution,
                cfg.algorithm.execution,
                device,
                collector_device,
            )
            training_log = TrainingLogger(
                context.run_dir,
                context.metrics,
                interval=context.logging.interval,
                initial_iteration=checkpoint["iteration"] if checkpoint else 0,
                initial_env_steps=checkpoint["learner"]["global_step"] if checkpoint else 0,
            )
            resources.callback(training_log.close)
            stop = ctx.Event()
            startup_rx, startup_tx = ctx.Pipe()
            resources.callback(startup_rx.close)
            resources.callback(startup_tx.close)
            metrics_queue = ctx.Queue(maxsize=cfg.queue_chunks + 1)
            resources.callback(metrics_queue.join_thread)
            resources.callback(metrics_queue.close)
            try:
                logger.info(
                    "APPO transition transport=%s weight_transport=%s chunk_device=%s learner=%s collector=%s",
                    transport,
                    weight_transport,
                    chunk_device,
                    device,
                    collector_device,
                )
                boot = session.boot_panel(
                    (
                        BootWorker("collector", log_dir / "collector.log"),
                        BootWorker("learner", log_dir / "learner.log"),
                    )
                )
                boot.message("starting collector")
                collector = CollectorWorker(
                    env_spec,
                    context.num_envs,
                    seed,
                    cfg,
                    str(collector_device),
                    stop,
                    startup_tx,
                    metrics_queue,
                )
                with self.collector_startup(
                    collector,
                    ctx,
                    resources=resources,
                    learner_device=device,
                    scheduling=context.cpu_scheduling,
                    name="appo-collector",
                    runtime=WorkerRuntime(
                        seed=seed,
                        log_path=log_dir / "collector.log",
                        cpu_scheduling=self.context.cpu_scheduling,
                    ),
                ) as worker:
                    resources.callback(stop_worker, worker)
                    resources.callback(stop.set)
                    startup_tx.close()
                    boot.message("waiting for collector environment metadata")
                    wait_ready(
                        worker,
                        startup_rx,
                        cfg.worker_timeout,
                        on_wait=boot.refresh,
                    )
                    dims, sim_device = startup_rx.recv()
                    if context.run is not None:
                        runs.annotate_run(context.run_dir, sim_device=sim_device)
                    boot.mark_ready("collector")
                    boot.message("building learner")
                    learner = APPOLearner(cfg, dims.obs_dim, dims.critic_dim, dims.action_dim, device)
                    if checkpoint is not None:
                        learner.load_state_dict(checkpoint["learner"])
                        restore_rng(checkpoint["rng"])
                    modules = {"actor": learner.actor, "critic": learner.critic}
                    norms = {"actor_norm": learner.actor.obs_normalizer, "critic_norm": learner.critic.obs_normalizer}
                    spec = inference_spec(learner.actor, learner.critic, dims)
                    # Keep shared stats and sender allocations alive until the child exits.
                    weights = WeightChannelShared(spec)
                    sender = (
                        GpuIpcWeightSender(weights, device)
                        if weight_transport == "cuda_ipc"
                        else HostWeightSender(weights)
                    )
                    sender.publish(modules, norms)
                    boot.mark_ready("learner")
                    # Fail before a collector is started, not on the first learner update.
                    if learner.actor.is_recurrent and cfg.algorithm.num_mini_batches > context.num_envs:
                        raise ValueError(
                            f"APPO GRU requires num_mini_batches <= num_envs, "
                            f"got {cfg.algorithm.num_mini_batches} and {context.num_envs}"
                        )
                    schema = chunk_schema(
                        cfg.rollout_steps,
                        dims.obs_dim // dims.obs_history,
                        dims.critic_dim // dims.critic_history,
                        dims.action_dim,
                        critic_history=dims.critic_history,
                        critic_uses_policy=dims.critic_uses_policy,
                        memory_size=learner.actor.memory_size,
                    )
                    if transport == "cuda_ipc":
                        # Parent owns the allocation until the collector has stopped.
                        slots = torch.empty(
                            (cfg.queue_chunks, context.num_envs, schema.feature_width),
                            device=device,
                            dtype=torch.float32,
                        )
                        ring_connection = GpuRingConnection(
                            RingCursors(), slots, schema, cfg.queue_chunks, context.num_envs
                        )
                        ring = ring_connection.endpoint()
                    else:
                        ring = HostTransitionRing(schema, cfg.queue_chunks, context.num_envs)
                        ring_connection = ring
                    history = ChunkHistory(dims.obs_history, dims.critic_history, dims.critic_uses_policy)
                    startup_rx.send(CollectorConnection(ring_connection, weights, sender.params, str(chunk_device)))
                    boot.start()
                    panel = session.metrics_panel(
                        total_iterations=cfg.max_iterations,
                        initial_iteration=training_log.iteration,
                        initial_env_steps=training_log.env_steps,
                        reductions=training_log.reductions,
                        default_reduction=training_log.default_reduction,
                    )
                    metrics_logger = TrainingMetrics(
                        [training_log, panel],
                        initial_iteration=training_log.iteration,
                        initial_env_steps=training_log.env_steps,
                    )
                metrics_logger.start()
                last_received = time.monotonic()
                wait_started = last_received
                while learner.update_count < cfg.max_iterations:
                    check_worker(worker)
                    # Sample starvation before consuming: the wait branch and
                    # the pre-consume depth are the only views that can show a
                    # starved learner; ring.size() after take_chunk is almost
                    # always zero because the collector runs at most one
                    # chunk ahead of queue_chunks capacity.
                    if not ring.has_next():
                        if time.monotonic() - last_received > cfg.worker_timeout:
                            raise TimeoutError(f"No APPO collector chunk for {cfg.worker_timeout}s")
                        metrics_logger.record({"collector/queue_depth": 0.0})
                        metrics_logger.flush()
                        stop.wait(0.001)
                        continue
                    wait_s = time.monotonic() - wait_started
                    pending_chunks = ring.size()
                    ingest_started = time.monotonic()
                    batch = take_chunk(ring, device, history)
                    # Ingest owns copies/enqueues and sideband receipt. The
                    # collector sends sideband after publication; no extra CUDA sync.
                    try:
                        record = metrics_queue.get(timeout=cfg.worker_timeout)
                    except Empty as exc:
                        check_worker(worker)
                        raise TimeoutError("Missing APPO collector metrics for published chunk") from exc
                    last_received = time.monotonic()
                    ingest_s = last_received - ingest_started
                    update_started = time.monotonic()
                    metrics = learner.update(batch)
                    optimize_s = time.monotonic() - update_started
                    publish_started = time.monotonic()
                    sender.publish(modules, norms)
                    weight_publish_s = time.monotonic() - publish_started
                    # Wall-clock boundaries only; publication owns its required CUDA completion.
                    update_s = time.monotonic() - update_started
                    cycle_s = time.monotonic() - wait_started
                    metrics_logger.record_timings(
                        timing_report(
                            record,
                            StageTimings(ingest_s, optimize_s, weight_publish_s, update_s, wait_s, cycle_s),
                        )
                    )
                    metrics_logger.record_episodes(record.returns, record.lengths)
                    metrics_logger.record(env_metric_values(record.env_metrics, gauge_prefix="env/"))
                    metrics_logger.record(
                        metric_values(
                            metrics,
                            record,
                            queue_depth=pending_chunks,
                        )
                    )
                    metrics_logger.advance(
                        iterations=learner.update_count - metrics_logger.iteration,
                        env_steps=learner.global_step - metrics_logger.env_steps,
                    )
                    iteration = learner.update_count
                    metrics_logger.flush(force=iteration == cfg.max_iterations)
                    if context.checkpoint.interval > 0 and iteration % context.checkpoint.interval == 0:
                        path = context.checkpoint_dir / f"checkpoint_{iteration}.pt"
                        self._save(learner, seed, path)
                        metrics_logger.checkpoint(str(path))
                    # Start the next idle interval after all learner-side work.
                    wait_started = time.monotonic()
                final_path = checkpoints.final_checkpoint_path(context.checkpoint_format, context.run_dir)
                self._save(learner, seed, final_path)
                metrics_logger.checkpoint(str(final_path))
            except BaseException:
                logger.exception("APPO learner failed")
                raise

    def play(self, policy: str) -> None:
        context = self.context
        env = context.resolve_env().make(
            num_envs=context.play_num_envs,
            mode="play",
            seed=context.seed,
            headless=context.render.headless if context.render else False,
            record=context.render.record if context.render else None,
        )
        with env.device_context():
            if not isinstance(env, ArrayRLEnv):
                raise TypeError("APPO requires a Torch ArrayRLEnv frontend")
            state = env.reset()
            device = self._device(env.device)
            dims = collector_metadata(env)
            with execution_device_context(device):
                actor = build_actor(context.rl_cfg.actor, dims.obs_dim, dims.action_dim).to(device)
                checkpoint = torch.load(policy, map_location=device, weights_only=False)
                actor.load_state_dict(checkpoint["learner"]["actor"])
                actor.eval()
                hidden = None
                if actor.is_recurrent:
                    hidden = torch.zeros(env.num_envs, actor.memory_size, dtype=torch.float32, device=device)
            renderer = create_renderer(env, context.render)
            try:
                with torch.no_grad():
                    while renderer is None or not renderer.is_closed:
                        if hidden is not None:
                            # ``episode_steps`` counts the steps of the current episode and
                            # returns to 0 on every reset. An explicit reset publishes a new
                            # observation without setting ``done``, so this covers it too.
                            state = env.state
                            reset = state.done | (state.episode_steps == 0)
                            hidden.masked_fill_(reset.to(device)[:, None], 0.0)
                        with execution_device_context(device):
                            obs = state.obs.policy.to(device)
                            if hidden is None:
                                actions = actor.mean(obs)
                            else:
                                actions, hidden = actor.mean_step(obs, hidden)
                        state = env.step(actions.to(env.device))
                        if renderer is not None:
                            renderer.render()
                        if context.render is None or context.render.record is None:
                            time.sleep(float(env.cfg.ctrl_dt))
            except KeyboardInterrupt:
                pass
            finally:
                if renderer is not None:
                    renderer.close()
