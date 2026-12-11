# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Async (heterogeneous collector/learner) FastSAC trainer.

``train()`` spawns collector and learner processes that exchange transitions
and weights through host shared memory or CUDA IPC. The parent resolves their
placement, probes the environment metadata, and manages the worker lifecycle.
CUDA simulation metadata is collected in a separate spawn worker.

Env dims and the play path reuse the sync FastSAC building blocks; the
per-process training bodies live in ``worker.py``. Select this topology with
``algo.asynchronous=true`` on the shared ``motrix.fastsac`` task.
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp

from motrix_env_core.observations import ObservationSpec
from motrix_env_core.registry import EnvBuildSpec
from motrix_env_core.renderer import RenderConfig
from motrix_env_core.sim.device import sim_device_context
from motrix_rl import checkpoints
from motrix_rl.console import TrainingPanelSession
from motrix_rl.console.boot import BootWorker
from motrix_rl.contracts import TrainerBase, TrainerContext
from motrix_rl.device import resolve_training_device
from motrix_rl.log.training_logger import TrainingLogger
from motrix_rl.log.training_metrics import TrainingMetrics
from motrix_rl.runs import annotate_run
from motrix_rl.topology import CollectorInfo, resolve_async_trainer_topology
from motrix_rl.worker import Worker, WorkerError, WorkerHandle, WorkerPlacement, WorkerRuntime
from motrix_rl_builtin.fastsac.agent import FastSacAgent
from motrix_rl_builtin.fastsac.async_impl.stats import (
    AsyncTrainingStatsAggregator,
    AsyncTrainingStatsSource,
)
from motrix_rl_builtin.fastsac.async_impl.topology import with_fastsac_transports
from motrix_rl_builtin.fastsac.async_impl.transport import (
    Control,
    FinalObsStorage,
    HostTransitionRing,
    RingCursors,
    WeightChannelShared,
    fastsac_inference_bundle_spec,
    fastsac_transition_schema,
)
from motrix_rl_builtin.fastsac.async_impl.transport.handshake import StartupHandshake
from motrix_rl_builtin.fastsac.async_impl.worker import (
    CollectorWorker,
    LearnerWorker,
    actor_param_numel,
    build_env,
)
from motrix_rl_builtin.fastsac.config import FastSacCfg
from motrix_rl_builtin.fastsac.wrap import FastSacEnvWrap

torch.set_float32_matmul_precision("high")


@dataclass(frozen=True)
class _EnvMetadata:
    observation_spec: ObservationSpec
    max_episode_steps: int | None
    action_low: tuple[float, ...]
    action_high: tuple[float, ...]


def _read_env_metadata(env: FastSacEnvWrap) -> _EnvMetadata:
    try:
        env.reset()
        return _EnvMetadata(
            env.observation_spec, env.max_episode_steps, tuple(env.action_low.tolist()), tuple(env.action_high.tolist())
        )
    finally:
        env.close()


@dataclass(frozen=True)
class _EnvProbe(Worker):
    env_spec: EnvBuildSpec
    sim_device: torch.device
    seed: int | None
    result: Connection

    def run(self) -> None:
        with self.result, sim_device_context(self.sim_device):
            env = build_env(self.env_spec, 1, torch.device("cpu"), seed=self.seed, sim_device=str(self.sim_device))
            self.result.send(_read_env_metadata(env))


class Trainer(TrainerBase):
    def __init__(self, *, context: TrainerContext[FastSacCfg]) -> None:
        env_name = context.env_name
        self._rlcfg = context.rl_cfg
        self._env_name = env_name
        self._env_spec = context.resolve_env()
        self._render = context.render
        self._resume_from = context.resume_from
        self._context = context

    # ------------------------------------------------------------------ setup
    def _probe(self, collector: CollectorInfo) -> _EnvMetadata:
        if collector.sim_device.type == "cpu":
            env = self._make_env(1, render=None, device=torch.device("cpu"), sim_device=str(collector.sim_device))
            return _read_env_metadata(env)

        ctx = mp.get_context("spawn")
        log_path = self._context.run_dir / "logs" / "env-probe.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        rx, tx = ctx.Pipe(duplex=False)
        with rx, tx:
            probe = _EnvProbe(self._env_spec, collector.sim_device, self._context.seed, tx)
            worker = probe.start(
                ctx,
                placement=WorkerPlacement(collector.numa_node, collector.cpus),
                runtime=WorkerRuntime(log_path=log_path),
            )
            tx.close()
            try:
                if not rx.poll(120):
                    worker.check()
                    raise TimeoutError(f"FastSAC environment probe timed out; see {log_path}")
                try:
                    metadata = rx.recv()
                except EOFError:
                    worker.join(2)
                    worker.check()
                    raise WorkerError(f"FastSAC environment probe returned no metadata; see {log_path}") from None
                worker.join(5)
                worker.check()
                return metadata
            finally:
                if worker.is_alive:
                    worker.terminate()
                    worker.join(5)
                    if worker.is_alive:
                        worker.kill()
                        worker.join()
                worker.close()

    def _make_env(
        self,
        num_envs: int,
        render: RenderConfig | None,
        device: torch.device | None = None,
        mode: str = "train",
        *,
        sim_device: str | None = None,
    ) -> FastSacEnvWrap:
        if device is None and self._rlcfg.device:
            device = torch.device(self._rlcfg.device)
        return build_env(
            self._env_spec,
            num_envs,
            device,
            render=render,
            mode=mode,
            seed=self._context.seed,
            sim_device=sim_device,
        )

    def _dims(self, env: FastSacEnvWrap):
        inner = env.env
        obs_dim = inner.observation_spec.policy.space.shape[-1]
        critic_obs_dim = inner.observation_spec.value_or_policy.space.shape[-1]
        act_dim = inner.action_space.shape[-1]
        low = env.action_low
        high = env.action_high
        action_scale = (high - low) / 2.0
        action_bias = (high + low) / 2.0
        return obs_dim, critic_obs_dim, act_dim, action_scale, action_bias

    def _make_agent(self, env: FastSacEnvWrap) -> FastSacAgent:
        obs_dim, critic_obs_dim, act_dim, action_scale, action_bias = self._dims(env)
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

    # ------------------------------------------------------------------ train
    def train(self) -> None:
        cfg = self._rlcfg
        num_iterations = cfg.trainer.num_learning_iterations
        async_options = cfg.trainer.async_options
        logging_interval = self._context.logging.interval
        save_interval = self._context.checkpoint.interval
        train_started_at = time.perf_counter()

        if self._context.logging.backend != "tensorboard":
            raise ValueError("FastSAC supports only the 'tensorboard' logging backend.")
        num_collectors = async_options.num_collectors
        num_learners = async_options.num_learners
        requested_sim = self._env_spec.sim_device
        sim_device = torch.device(requested_sim)
        # Multiple learners place independently of a fixed simulation GPU.
        learner_sim = sim_device if num_learners == 1 else torch.device("cpu")
        default_device = resolve_training_device(learner_sim, cfg.device)
        if num_learners < 1:
            raise ValueError(f"num_learners must be >= 1, got {num_learners}")
        if num_learners > 1 and num_collectors % num_learners != 0:
            raise ValueError(f"num_collectors={num_collectors} must divide evenly across num_learners={num_learners}")
        if cfg.agent.batch_size % num_learners != 0:
            raise ValueError(
                f"agent.batch_size={cfg.agent.batch_size} must divide evenly across num_learners={num_learners}"
            )
        # NUMA placement (see async_impl/topology.py): each learner binds to
        # its GPU's PCIe-local node and every collector follows its owning
        # learner, so a collector/learner pair never straddles a NUMA node.
        # Falls back to the OS default placement on single-node hosts.
        cpus_per_collector = async_options.cpus_per_collector
        num_envs = self._context.num_envs
        # Env-step accounting follows the collector side: each collector
        # step ingests one batch of its own env shard, so the aggregate
        # counter times the shard size is the true transition count (the
        # learner's global_step is an iteration counter that can drift
        # from collection under non-strict UTD).
        topology = resolve_async_trainer_topology(
            num_envs,
            num_collectors,
            num_learners,
            async_options.learner_devices,
            async_options.collector_inference_device,
            default_device,
            cpus_per_collector=cpus_per_collector,
            sim_device=requested_sim,
        )
        per_collector_envs = num_envs // num_collectors
        probe = self._probe(topology.collectors[0])
        observation_spec = probe.observation_spec
        max_episode_steps = probe.max_episode_steps
        frame_dim = observation_spec.policy.frame_space.shape[-1]
        value_frame_dim = observation_spec.value_or_policy.frame_space.shape[-1]
        dims = (
            observation_spec.policy.space.shape[-1],
            observation_spec.value_or_policy.space.shape[-1],
            len(probe.action_low),
        )
        obs_dim, critic_obs_dim, act_dim = dims
        low = torch.tensor(probe.action_low, dtype=torch.float32, device="cpu")
        high = torch.tensor(probe.action_high, dtype=torch.float32, device="cpu")
        action_scale = (high - low) / 2.0
        action_bias = (high + low) / 2.0
        param_numel = actor_param_numel(cfg, dims, action_scale, action_bias)
        topology = with_fastsac_transports(topology, async_options, param_numel)
        learner_devices = [learner.device for learner in topology.learners]
        collector_devices = [collector.infer_device for collector in topology.collectors]
        numa_nodes = [collector.numa_node for collector in topology.collectors]
        learner_numa_nodes = [learner.numa_node for learner in topology.learners]
        env_shards = topology.env_shards
        transition_channels = topology.transition_channels
        weight_channels = topology.weight_channels
        ring_ipc = [channel.use_cuda_ipc for channel in transition_channels]
        weight_ipc = [channel.use_cuda_ipc for channel in weight_channels]
        # Provenance for performance snapshots: record the devices this run
        # actually uses (topology is the single source of truth), not the
        # host inventory.
        sim_devices = [str(collector.sim_device) for collector in topology.collectors]
        annotate_run(
            self._context.run_dir,
            sim_device=sim_devices[0],
            collector_sim_devices=sim_devices,
        )
        final_obs_enabled = max_episode_steps is not None
        transition_schema = fastsac_transition_schema(frame_dim, value_frame_dim, act_dim)
        rings: list[HostTransitionRing | RingCursors] = [
            RingCursors()
            if ipc
            else HostTransitionRing(
                transition_schema,
                async_options.ring_capacity,
                shard,
                payload_store=(
                    FinalObsStorage(async_options.ring_capacity, shard, frame_dim, value_frame_dim)
                    if final_obs_enabled
                    else None
                ),
            )
            for ipc, shard in zip(ring_ipc, env_shards)
        ]
        weights = [
            WeightChannelShared(fastsac_inference_bundle_spec(obs_dim, param_numel)) for _ in range(num_collectors)
        ]
        control = Control(num_collectors)

        resume_step = 0
        is_resume = False
        if self._resume_from:
            # Peek global_step so the collector warms up with the loaded policy and
            # the shared async counters continue from the checkpoint iteration.
            ckpt = torch.load(self._resume_from, map_location="cpu", weights_only=False)
            resume_step = int(ckpt.get("global_step", 0))
            is_resume = resume_step > 0
            control.resume_collector_steps(resume_step)
            control.global_step = resume_step

        # Parent-only: the live logger holds a thread and locks and never reaches the workers.
        training_log = TrainingLogger(
            self._context.run_dir,
            self._context.metrics,
            interval=logging_interval,
            live_only_prefixes=("sys/",),
            initial_iteration=resume_step,
            initial_env_steps=resume_step * num_envs,
        )
        if self._resume_from:
            training_log.event(
                "resumed", iteration=resume_step, data={"path": str(self._resume_from), "global_step": resume_step}
            )

        ctx = mp.get_context("spawn")
        collector_data_queues = [ctx.Queue(maxsize=8) for _ in range(num_collectors)]
        # Parent-owned panel data pipeline: collectors publish rollout snapshots
        # through collector_data_queues, while learners publish training payloads
        # through learner_data_queue. The parent aggregates both streams and
        # fans each normalized sample out to independent panel and logging consumers.
        learner_data_queue = ctx.Queue(maxsize=8 * max(num_collectors + num_learners, 1))
        # Startup handshake (parent-arbitrated, see transport/handshake.py):
        # learners ship slot tensors through the per-collector one-shot
        # queues; workers report readiness, the parent renders a boot panel
        # and releases everyone at once.
        handshake = StartupHandshake(ctx, num_collectors)
        seed = self._context.seed
        unique_collector_devices = list(dict.fromkeys(str(d) for d in collector_devices))
        collector_banner = (
            unique_collector_devices[0] if len(unique_collector_devices) == 1 else unique_collector_devices
        )
        print(
            f"[motrix.fastsac async] collector/learner training '{self._env_name}' learner={learner_devices[0]} "
            f"learner_replicas={num_learners} "
            + (f"learner_devices={[str(d) for d in learner_devices]} " if num_learners > 1 else "")
            + f"collector_env={list(dict.fromkeys(sim_devices))} collector_inference={collector_banner} "
            f"num_collectors={num_collectors} "
            f"numa_nodes={numa_nodes} learner_numa_nodes={learner_numa_nodes} "
            f"num_envs={num_envs} iters={num_iterations} "
            f"from={resume_step} utd_mode={async_options.utd_mode}"
        )

        rendezvous_file = None
        if num_learners > 1:
            # Resolve to an absolute path: init_method="file://<relative>" is
            # URL-parsed (host/path), which mangles a relative run_dir into a
            # bogus absolute path and blocks forever inside the file store.
            rendezvous_path = (self._context.run_dir / "ddp_rendezvous").resolve()
            rendezvous_path.parent.mkdir(parents=True, exist_ok=True)
            rendezvous_path.unlink(missing_ok=True)  # the file store requires a fresh file
            rendezvous_file = str(rendezvous_path)
        learner_tasks = [
            LearnerWorker(
                cfg=cfg,
                num_envs=num_envs,
                dims=dims,
                action_scale=action_scale,
                action_bias=action_bias,
                rings=[rings[i] for i in range(num_collectors) if transition_channels[i].consumer_id == rank],
                weights=[weights[i] for i in range(num_collectors) if weight_channels[i].producer_id == rank],
                control=control,
                num_iterations=num_iterations,
                logging_interval=logging_interval,
                save_interval=save_interval,
                run_dir=str(self._context.run_dir),
                checkpoint_dir=str(self._context.checkpoint_dir),
                checkpoint_format=self._context.checkpoint_format,
                resume_from=self._resume_from,
                handshake=handshake,
                rank=rank,
                observation_spec=observation_spec,
                learner_data_queue=learner_data_queue,
                num_learners=num_learners,
                rendezvous_file=rendezvous_file,
                learner_device=topology.learners[rank].device,
                report_topology=topology if rank == 0 else None,
                notify_checkpoints=training_log.live.enabled,
                all_rings=rings,
                weight_ipc=[weight_ipc[i] for i in range(num_collectors) if weight_channels[i].producer_id == rank],
                collector_ids=[
                    transition_channels[i].channel_id
                    for i in range(num_collectors)
                    if transition_channels[i].consumer_id == rank
                ],
                final_obs_enabled=final_obs_enabled,
            )
            for rank in range(num_learners)
        ]
        collector_tasks = [
            CollectorWorker(
                env_spec=self._env_spec,
                cfg=cfg,
                num_envs=env_shards[i],
                dims=dims,
                action_scale=action_scale,
                action_bias=action_bias,
                ring=rings[i],
                weights=weights[i],
                control=control,
                collector_data_queue=collector_data_queues[i],
                num_iterations=num_iterations,
                logging_interval=logging_interval,
                is_resume=is_resume,
                seed=None if seed is None else seed + i,
                collector_id=i,
                collector_device=topology.collectors[i].infer_device,
                handshake=handshake,
                sim_device=sim_devices[i],
            )
            for i in range(num_collectors)
        ]
        log_dir = self._context.run_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        learner_log_name = (lambda rank: f"learner{rank}.log") if num_learners > 1 else (lambda rank: "learner.log")
        p_learners: list[WorkerHandle] = []
        p_collectors: list[WorkerHandle] = []
        worker_logs: dict[str, Path] = {}
        failures: dict[str, WorkerError] = {}
        session = TrainingPanelSession.open(title=f"{self._env_name}/motrix.fastsac", screen=True)

        def check_workers() -> bool:
            for worker in (*p_learners, *p_collectors):
                if worker.name in failures:
                    continue
                try:
                    worker.check()
                except WorkerError as exc:
                    failures[worker.name] = exc
                    control.set_stop()
                    training_log.event(
                        "worker_crashed",
                        iteration=control.collector_steps // num_collectors,
                        data={
                            "worker": worker.name,
                            "exitcode": worker.exitcode,
                            "error_log": worker_logs[worker.name].relative_to(self._context.run_dir).as_posix(),
                        },
                    )
            return bool(failures)

        def shutdown(workers: list[WorkerHandle]) -> None:
            for worker in workers:
                try:
                    worker.join(timeout=8.0)
                    if worker.is_alive:
                        worker.terminate()
                        worker.join(timeout=3.0)
                    if worker.is_alive:
                        worker.kill()
                        worker.join(timeout=3.0)
                except Exception as exc:
                    print(f"[motrix.fastsac async] shutdown of {worker.name} failed: {exc}")

        def close_resources() -> None:
            # Independent cleanup attempts preserve the original training failure.
            resources = [
                session,
                training_log,
                handshake,
                learner_data_queue,
                *collector_data_queues,
                *p_learners,
                *p_collectors,
            ]
            for resource in resources:
                try:
                    resource.close()
                except Exception as exc:
                    print(f"[motrix.fastsac async] closing resource failed: {exc}")

        try:
            for rank, task in enumerate(learner_tasks):
                name = "fastsac-async-learner" if num_learners == 1 else f"fastsac-async-learner-{rank}"
                worker_logs[name] = log_dir / learner_log_name(rank)
                p_learners.append(
                    task.start(
                        ctx,
                        name=name,
                        placement=WorkerPlacement(
                            numa_node=learner_numa_nodes[rank] if learner_numa_nodes else None,
                            cpus=tuple(topology.learners[rank].cpus) if learner_numa_nodes else (),
                        ),
                        runtime=WorkerRuntime(seed=None if seed is None else seed + rank, log_path=worker_logs[name]),
                    )
                )
            for i, task in enumerate(collector_tasks):
                name = f"fastsac-async-collector-{i}"
                worker_logs[name] = log_dir / f"collector{i}.log"
                p_collectors.append(
                    task.start(
                        ctx,
                        name=name,
                        placement=WorkerPlacement(numa_node=numa_nodes[i], cpus=tuple(topology.collectors[i].cpus)),
                        runtime=WorkerRuntime(seed=task.seed, log_path=worker_logs[name]),
                    )
                )
        except BaseException:
            control.set_stop()
            handshake.release()
            shutdown(p_collectors)
            shutdown(p_learners)
            close_resources()
            raise

        # -------------------------------------------------- startup panel + barrier
        # Workers boot at different speeds (env/kernel compile vs CUDA init and
        # the DDP rendezvous). The parent tracks readiness on a live table and
        # releases everyone at once, so stepping starts in lockstep. A worker
        # crash or the boot timeout aborts via the shared stop flag.
        expected = {("collector", i) for i in range(num_collectors)} | {("learner", r) for r in range(num_learners)}
        ready: set[tuple[str, int]] = set()
        boot_deadline = time.monotonic() + max(float(os.environ.get("MOTRIX_BOOT_TIMEOUT_S", "600")), 30.0)
        boot_logs = {
            **{("collector", i): log_dir / f"collector{i}.log" for i in range(num_collectors)},
            **{("learner", rank): log_dir / learner_log_name(rank) for rank in range(num_learners)},
        }
        # Worker identities are spawn-fixed; readiness is reported as events.
        workers = tuple(BootWorker(f"{role}[{index}]", boot_logs[role, index]) for role, index in sorted(expected))
        boot = session.boot_panel(workers)

        # Panel-data state must exist BEFORE the boot barrier: the handoff
        # loop below drains the same queues the training panel will use, so
        # the transition between panels is a data-source switch, not a wait.
        stats_source = AsyncTrainingStatsSource(
            num_envs=num_envs,
            num_collectors=num_collectors,
            num_learners=num_learners,
            num_iterations=num_iterations,
            resume_step=resume_step,
            collector_data_queues=collector_data_queues,
            learner_data_queue=learner_data_queue,
            control=control,
            per_collector_stats=dict.fromkeys(range(num_collectors)),
            learner_payloads=dict.fromkeys(range(num_learners)),
        )

        try:
            abort_reason: str | None = None
            boot.refresh()
            while len(ready) < len(expected):
                fresh = handshake.drain_ready()
                if fresh:
                    ready |= fresh
                    boot.mark_ready(*(f"{role}[{index}]" for role, index in fresh))
                boot.refresh()  # log tails advance even without new readiness
                if check_workers():
                    raise next(iter(failures.values()))
                if time.monotonic() > boot_deadline:
                    control.set_stop()
                    missing = sorted(expected - ready)
                    abort_reason = f"worker startup timed out after 600s; missing: {missing}"
                    break
                time.sleep(0.25)
            # ------------------------------------------------ handoff phase
            # Release the barrier NOW: the handoff gate below waits for
            # collectors to step (shared counters), and workers held at
            # wait_for_start cannot step — waiting for the gate before
            # releasing is a parent/child deadlock.
            if abort_reason is None:
                handshake.release()
            # The barrier released every worker, but the training panel's
            # queue-fed stats have not converged yet. Keep the SAME Live
            # (and alt screen) running with a shared-counter progress
            # view — every field is well-defined immediately — until the
            # quiescence gate opens, then fall through to the training
            # panel whose first frame is therefore fully aggregated.
            if abort_reason is None:
                boot.start()
                while not stats_source.data_ready():
                    for notice in stats_source.drain():
                        training_log.event("checkpoint_saved", iteration=notice["step"], data={"path": notice["path"]})
                    # A run shorter than replay warmup may end without an
                    # update payload; let normal shutdown collect its result.
                    if all(not p.is_alive for p in p_learners):
                        break
                    if check_workers():
                        raise next(iter(failures.values()))
                    boot.message(stats_source.handoff_gate_line())
                    time.sleep(0.25)
            if abort_reason is not None:
                session.close()
                print(f"[motrix.fastsac async] {abort_reason}; aborting.")
                raise RuntimeError(abort_reason)
            stats_aggregator = AsyncTrainingStatsAggregator(
                learning_starts=cfg.agent.learning_starts,
            )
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
            metrics.advance(
                iterations=control.collector_steps // num_collectors - metrics.iteration,
                env_steps=control.collector_steps * per_collector_envs - metrics.env_steps,
            )
            metrics.start()
            training_log.event("run_started", iteration=resume_step, data={"workers": len(expected)})
        except BaseException:
            control.set_stop()
            handshake.release()
            shutdown(p_collectors)
            shutdown(p_learners)
            close_resources()
            raise
        finally:
            handshake.release()  # idempotent; frees workers on an aborted boot
        # -------------------------------------------------- parent-owned panel
        # The parent is the only process that sees every worker (collectors'
        # rollout snapshots + every learner rank's payload) AND the whole
        # machine: it is unbound, so the system panel shows all cores, and
        # workers stay peers with no "primary renderer" role.

        try:
            # monitor: exit when every learner has finished; abort all if any worker crashes.
            while True:
                if check_workers():
                    break
                if all(not worker.is_alive for worker in p_learners):
                    break
                if (sample := stats_aggregator.collect(stats_source)) is not None:
                    metrics.record(sample.scalars)
                    metrics.record_timings(sample.timings)
                    metrics.advance(
                        iterations=sample.step - metrics.iteration,
                        env_steps=sample.env_steps - metrics.env_steps,
                    )
                    for notice in sample.checkpoint_notices:
                        metrics.checkpoint(notice["path"], iteration=notice["step"])
                    if sample.warmup_done:
                        metrics.event("warmup_done")
                    metrics.flush()
                time.sleep(0.5)
        finally:
            # Ctrl+C reaches the parent as KeyboardInterrupt and every worker via
            # its SIGINT handler (stop-flag unwind). Shutdown is an escalation
            # ladder with per-step exception isolation: one stuck child must
            # never skip the cleanup of the others (that is how orphans holding
            # GPU memory were produced).
            control.set_stop()

            shutdown(p_collectors)
            shutdown(p_learners)
            check_workers()
            try:
                if (sample := stats_aggregator.collect(stats_source)) is not None:
                    metrics.record(sample.scalars)
                    metrics.record_timings(sample.timings)
                    metrics.advance(
                        iterations=sample.step - metrics.iteration,
                        env_steps=sample.env_steps - metrics.env_steps,
                    )
                    for notice in sample.checkpoint_notices:
                        metrics.checkpoint(notice["path"], iteration=notice["step"])
                    if sample.warmup_done:
                        metrics.event("warmup_done")
            except Exception:
                pass
            try:
                wall_time_s = time.perf_counter() - train_started_at
                collector_steps = control.collector_steps
                total_env_steps = collector_steps * per_collector_envs
                metrics.advance(
                    iterations=collector_steps // num_collectors - metrics.iteration,
                    env_steps=total_env_steps - metrics.env_steps,
                )
                metrics.flush(force=True)
                annotate_run(
                    self._context.run_dir,
                    performance={
                        "num_envs": num_envs,
                        "iterations": num_iterations,
                        "total_env_steps": total_env_steps,
                        "wall_time_s": round(wall_time_s, 1),
                        "mean_env_steps_per_s": int(total_env_steps / max(wall_time_s, 1e-9)),
                    },
                )
            finally:
                close_resources()

        if failures:
            raise next(iter(failures.values()))
        # The primary learner wrote the final checkpoint before exiting cleanly.
        final_path = checkpoints.final_checkpoint_path(self._context.checkpoint_format, self._context.run_dir)
        if final_path.exists():
            training_log.event("checkpoint_saved", iteration=training_log.iteration, data={"path": str(final_path)})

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
