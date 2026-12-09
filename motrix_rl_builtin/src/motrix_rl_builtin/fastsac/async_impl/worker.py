# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Process entry points and shared builders for the M1 two-process trainer.

The collector process runs the env + inference policy and feeds the shared
transition ring; the learner process drains the ring, trains, publishes
weights, and sends normalized training payloads to the parent. The parent owns
panel rendering, TensorBoard/live logging, and checkpoint event recording. Both are spawned by
:class:`~motrix_rl_builtin.fastsac.async_impl.train.Trainer`. Workers store explicit
configuration and IPC handles; the core worker bootstrap applies logging,
placement and runtime settings before their task runs.
"""

from __future__ import annotations

# ruff: noqa: I001 -- inherited CPU startup import must precede Torch

import logging
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from multiprocessing.queues import Queue
from pathlib import Path
from queue import Empty, Full

# Import the framework bootstrap before this module's first Torch import.
from motrix_rl.worker import Worker, WorkerContext

import torch

from motrix_env_core.metrics import CollectedMetrics, merge_collected_metrics
from motrix_env_core.observations import ObservationSpec
from motrix_env_core.registry import EnvBuildSpec
from motrix_rl.log.collector_stats import CollectorStats
from motrix_env_core.sim.device import execution_device_context
from motrix_rl import checkpoints, runs
from motrix_rl.system_metrics import capture_system_info
from motrix_rl.topology import AsyncTrainerTopology
from motrix_rl_builtin.fastsac.agent import FastSacAgent
from motrix_rl_builtin.fastsac.async_impl.collector import Collector
from motrix_rl_builtin.fastsac.async_impl.learner import CollectorEndpoint, Learner
from motrix_rl_builtin.fastsac.async_impl.learner_stats import LearnerStatsPublisher
from motrix_rl_builtin.fastsac.async_impl.transport import (
    Control,
    FinalObsStorage,
    GpuIpcTransitionRing,
    GpuIpcWeightSender,
    HostTransitionRing,
    HostWeightSender,
    RingCursors,
    WeightChannelShared,
    fastsac_transition_schema,
    weight_receiver_for,
)
from motrix_rl_builtin.fastsac.async_impl.transport.handshake import StartupHandshake
from motrix_rl_builtin.fastsac.config import FastSacCfg
from motrix_rl_builtin.fastsac.wrap import FastSacEnvWrap

logger = logging.getLogger(__name__)


def build_env(env_spec: EnvBuildSpec, num_envs: int, seed: int | None = None) -> FastSacEnvWrap:
    env = env_spec.make(num_envs=num_envs, seed=seed)
    return FastSacEnvWrap(env, env.device)


def actor_param_numel(cfg: FastSacCfg, dims, action_scale, action_bias) -> int:
    """Total actor parameter count, used to size the shared weight buffer.

    Builds a throwaway CPU actor mirroring the learner's — device-independent, so
    the parent can size shared memory without touching CUDA.
    """
    from motrix_rl_builtin.fastsac.networks import Actor

    obs_dim, _critic_obs_dim, act_dim = dims
    a = cfg.agent
    actor = Actor(
        n_obs=obs_dim,
        n_act=act_dim,
        hidden_dim=a.actor_hidden_dim,
        log_std_max=a.log_std_max,
        log_std_min=a.log_std_min,
        use_tanh=a.use_tanh,
        use_layer_norm=a.use_layer_norm,
        action_scale=action_scale,
        action_bias=action_bias,
        device="cpu",
    )
    return sum(p.numel() for p in actor.parameters())


def build_agent(
    cfg: FastSacCfg,
    dims: tuple[int, int, int],
    num_envs: int,
    device: torch.device,
    action_scale: torch.Tensor | None,
    action_bias: torch.Tensor | None,
    world_size: int = 1,
    final_obs_bootstrap: bool = False,
    observation_spec: ObservationSpec | None = None,
) -> FastSacAgent:
    """Build the learner's ``FastSacAgent``.

    ``dims`` is ``(obs_dim, critic_obs_dim, act_dim)``. ``action_scale`` /
    ``action_bias`` map the tanh-squashed policy output to the env action
    range (``None`` = identity). ``world_size`` is the DDP learner-rank count.
    ``final_obs_bootstrap`` enables the replay buffer's terminal-observation
    storage for time-limit-truncated bootstrapping.
    """
    obs_dim, critic_obs_dim, act_dim = dims
    return FastSacAgent(
        obs_dim=obs_dim,
        critic_obs_dim=critic_obs_dim,
        act_dim=act_dim,
        num_envs=num_envs,
        cfg=cfg.agent,
        device=device,
        action_scale=action_scale,
        action_bias=action_bias,
        world_size=world_size,
        final_obs_bootstrap=final_obs_bootstrap,
        observation_spec=observation_spec,
    )


# ------------------------------------------------------------------ collector process
def _install_graceful_sigint(control: Control) -> None:
    """Turn SIGINT (terminal Ctrl+C hits the whole process group) into the
    shared stop flag so the worker unwinds at its next loop safe point instead
    of dying mid-CUDA/queue operation with a traceback.

    A worker blocked inside a NCCL collective never returns to the interpreter,
    so the handler cannot fire there — the parent's escalation ladder
    (join -> terminate -> kill, see train.py) is the backstop for that case.
    """
    import signal

    def _handler(signum, frame):  # noqa: ARG001
        control.set_stop()

    try:
        signal.signal(signal.SIGINT, _handler)
    except ValueError:  # not on the main thread (defensive; workers are processes)
        pass


def publish_collector_stats(queue: Queue, snapshot: CollectorStats) -> None:
    """Replace stale gauges without dropping unconsumed episode deltas."""
    pending = CollectedMetrics()
    try:
        while True:
            pending = merge_collected_metrics(pending, queue.get_nowait().env_metrics)
    except Empty:
        pass
    queue.put(replace(snapshot, env_metrics=merge_collected_metrics(pending, snapshot.env_metrics)))


@dataclass(kw_only=True)
class CollectorWorker(Worker):
    """Collect transitions with child-owned environment and inference endpoints."""

    env_spec: EnvBuildSpec
    cfg: FastSacCfg
    num_envs: int
    dims: tuple[int, int, int]
    action_scale: torch.Tensor
    action_bias: torch.Tensor
    ring: HostTransitionRing | RingCursors
    weights: WeightChannelShared
    control: Control
    collector_data_queue: Queue
    num_iterations: int
    logging_interval: int
    is_resume: bool
    seed: int | None
    handshake: StartupHandshake
    collector_device: torch.device
    collector_id: int = 0

    def run(self, context: WorkerContext) -> None:
        with execution_device_context(torch.device(self.env_spec.sim_device)):
            self._collect(context)

    def _collect(self, context: WorkerContext) -> None:
        ring = self.ring
        _install_graceful_sigint(self.control)
        env: FastSacEnvWrap | None = None
        collector: Collector | None = None
        try:
            opts = self.cfg.trainer.async_options
            obs_dim, critic_obs_dim, act_dim = self.dims
            env_started = time.perf_counter()
            env = build_env(self.env_spec, self.num_envs, seed=self.seed)
            obs, critic_obs = env.reset()
            logger.info(
                "collector startup: env build (scene + manager kernels) finished in %.3fs",
                time.perf_counter() - env_started,
            )
            # Handshake: build the endpoints from the slot tensors the learners
            # shipped before the collector is wired up. Weight slots come from
            # the publishing learner (rank 0), CUDA-IPC transition-ring slots
            # from the learner that drains this collector's ring (its owner —
            # always rank 0 in the single-learner topology).
            weight_slots = self.handshake.await_weight_slots(self.collector_id)
            ring_slots = self.handshake.await_ring_slots(self.collector_id)
            weight_rx = weight_receiver_for(self.weights, weight_slots)
            if isinstance(ring, RingCursors):
                if ring_slots is None:
                    raise RuntimeError("the learner shipped no transition-ring slots for the IPC ring handshake")
                ring_slots, final_store = ring_slots
                ring = GpuIpcTransitionRing(
                    ring,
                    ring_slots,
                    fastsac_transition_schema(
                        env.observation_spec.policy.frame_space.shape[-1],
                        env.observation_spec.value_or_policy.frame_space.shape[-1],
                        act_dim,
                    ),
                    opts.ring_capacity,
                    self.num_envs,
                    payload_store=final_store,
                )
            collector = Collector(
                env,
                self.cfg,
                obs_dim,
                act_dim,
                self.action_scale,
                self.action_bias,
                ring,
                weight_rx,
                self.control,
                collector_device=self.collector_device,
                is_resume=self.is_resume,
                collector_id=self.collector_id,
            )
            collector.reset(obs, critic_obs)
            collector.sync_weights()
            warmup_started = time.perf_counter()
            collector.warmup_inference()
            logger.info(
                "collector startup: inference warmup (torch.compile + CUDA graphs) finished in %.3fs",
                time.perf_counter() - warmup_started,
            )

            # Startup barrier: report readiness and hold until every worker (all
            # collectors AND learners) has booted, so stepping starts in lockstep
            # — warmup counters, weight generations and generation merge align
            # from step one instead of converging mid-run.
            self.handshake.report_ready("collector", self.collector_id)
            self.handshake.wait_for_start(self.control)
            if self.control.stop:
                return

            # First snapshot once a few steps have landed: the parent's panel
            # quiescence gate opens early (not after a full logging window of
            # silence) while the handoff progress view gets to show real steps,
            # and the snapshot already carries a little real data. The
            # per-interval send below then replaces it.
            first_stats_steps = 10
            first_stats_sent = False
            last_stats_step = self.control.collector_steps_at(self.collector_id)

            affinity_active = False
            with ExitStack() as affinity_scope:
                while (
                    not self.control.stop and self.control.collector_steps_at(self.collector_id) < self.num_iterations
                ):
                    if not collector.step_once():
                        time.sleep(opts.idle_sleep_s)  # ring full -> backpressure
                        continue
                    if not affinity_active:
                        affinity_scope.enter_context(context.cpu_affinity())
                        affinity_active = True
                    steps = self.control.collector_steps_at(self.collector_id)
                    if not first_stats_sent and steps >= first_stats_steps:
                        first_stats_sent = True
                        publish_collector_stats(self.collector_data_queue, collector.snapshot_stats())
                        last_stats_step = steps
                    elif steps % max(self.logging_interval, 1) == 0:
                        publish_collector_stats(self.collector_data_queue, collector.snapshot_stats())
                        last_stats_step = steps
            # Completed episodes are increments, not disposable gauge snapshots.
            # Publish partial windows before shutdown so the parent's final drain
            # includes every successfully collected transition exactly once.
            if self.control.collector_steps_at(self.collector_id) > last_stats_step:
                publish_collector_stats(self.collector_data_queue, collector.snapshot_stats())
        finally:
            self.control.set_stop()  # stop even if restoring affinity fails
            try:
                if collector is not None:
                    collector.close()
            finally:
                if env is not None:
                    env.close()


# ------------------------------------------------------------------ learner process
@dataclass(kw_only=True)
class LearnerWorker(Worker):
    """One learner process; ``rank 0`` additionally owns stats aggregation,
    logging and checkpointing.

    ``final_obs_enabled`` requests truncation bootstrapping and learner-owned
    CUDA final-observation buffers for IPC rings.
    ``collector_ids`` gives the global collector ID for each local ring/weight
    endpoint, preserving channel identity when ownership is non-contiguous.

    Multi-learner (DDP) specifics: ``rings`` is this rank's slice (the parent
    partitions by collector ownership) while ``all_rings`` is the full list
    (rank-0 logging only); ``weights`` is this rank's slice of the weight
    channels — every learner publishes to its OWN collectors only; update
    counts are derived from the global progress basis (see
    ``Learner.maybe_train``).
    """

    cfg: FastSacCfg
    num_envs: int
    dims: tuple[int, int, int]
    action_scale: torch.Tensor
    action_bias: torch.Tensor
    rings: list[HostTransitionRing | RingCursors]
    weights: list[WeightChannelShared]
    control: Control
    num_iterations: int
    logging_interval: int
    save_interval: int
    run_dir: str
    checkpoint_dir: str
    checkpoint_format: str
    resume_from: str | None
    handshake: StartupHandshake
    all_rings: list[HostTransitionRing | RingCursors]
    weight_ipc: list[bool]
    collector_ids: list[int]
    learner_data_queue: Queue
    rank: int = 0
    num_learners: int = 1
    rendezvous_file: str | None = None
    learner_device: torch.device
    report_topology: AsyncTrainerTopology | None = None
    final_obs_enabled: bool = False
    notify_checkpoints: bool = False
    observation_spec: ObservationSpec | None = None

    def run(self, context: WorkerContext) -> None:
        is_primary = self.num_learners == 1 or self.rank == 0
        if self.num_learners > 1:
            import torch.distributed as dist
        else:
            dist = None
        _install_graceful_sigint(self.control)
        try:
            opts = self.cfg.trainer.async_options
            # GPU model discovery initializes CUDA, so the primary learner owns it.
            if self.report_topology is not None:
                runs.annotate_run(self.run_dir, system=capture_system_info(topology=self.report_topology))
            num_collectors = len(self.all_rings)
            device = self.learner_device
            if self.num_learners > 1:
                if device.type != "cuda" or device.index is None:
                    raise ValueError(f"multi-learner requires explicit indexed CUDA learner devices, got {device}")
                torch.cuda.set_device(device)
                # Bounded collective timeout: with the default 30-minute timeout a
                # rank waiting on a crashed/blocked peer hangs until the parent's
                # force-kill instead of unwinding through its own error path.
                import datetime as _dt

                dist.init_process_group(
                    "nccl",
                    init_method=f"file://{self.rendezvous_file}",
                    rank=self.rank,
                    world_size=self.num_learners,
                    timeout=_dt.timedelta(seconds=90),
                )
            # Replay buffer sized by THIS rank's env shard: each learner drains only
            # its collectors' rings, so every ingested batch carries
            # num_envs // num_learners envs (env-level sharding keeps each env's
            # full trajectory — and n-step adjacency — inside one rank). The batch
            # math still divides the GLOBAL batch_size by world_size, so per-rank
            # sample rows == batch_size / num_learners, matching DDP averaging.
            agent_started = time.perf_counter()
            agent = build_agent(
                self.cfg,
                self.dims,
                self.num_envs // self.num_learners,
                device,
                self.action_scale,
                self.action_bias,
                world_size=self.num_learners,
                final_obs_bootstrap=self.final_obs_enabled,
                observation_spec=self.observation_spec,
            )
            if self.resume_from:
                ckpt = torch.load(self.resume_from, map_location=device, weights_only=False)
                agent.load_state_dict(ckpt, load_optimizers=True)
            logger.info(
                "learner startup: agent build%s finished in %.3fs",
                " + checkpoint load" if self.resume_from else "",
                time.perf_counter() - agent_started,
            )

            resume_step = self.control.collector_steps // num_collectors  # full-batch equivalents
            per_collector_envs = self.num_envs // num_collectors
            # Build one sender endpoint per collector owned by this rank and ship
            # the slot tensors BEFORE
            # the first publish so each collector (blocking on its handshake queue)
            # builds the matching receiver from step one. The IPC transition-ring
            # slots ship in the same one-shot message: this process is the owner
            # (it allocated the device tensor and must keep it alive), the
            # collector maps it through the queue's CUDA-IPC reducers.
            # Transport per channel was decided by the parent topology pass
            # (weight_channels, indexed per collector); this process only
            # constructs the endpoints — the bundle spec (sized by the parent
            # with one throwaway CPU actor) already fixes both transports'
            # buffer sizes.
            weight_txs = []
            for j, shared in enumerate(self.weights):
                channel = self.collector_ids[j]
                # CUDA-IPC device slots when the topology resolved IPC for this
                # channel (the collector infers on this rank's GPU), host
                # shared-memory slots otherwise; this rank is the exporter (its
                # CUDA context must keep the slot tensors alive).
                tx = GpuIpcWeightSender(shared, device) if self.weight_ipc[j] else HostWeightSender(shared)
                self.handshake.ship_weight_slots(channel, tx.params)
                weight_txs.append(tx)
            # Wrap RingCursors into GpuIpcTransitionRing (allocating the device slots
            # and shipping them to the collector) BEFORE building the endpoints —
            # the endpoints must hold the FINAL ring objects the drain path uses.
            for j, ring in enumerate(self.rings):
                collector_id = self.collector_ids[j]
                ring_slots = None
                if isinstance(ring, RingCursors):
                    if device.type != "cuda":
                        raise RuntimeError("the IPC transition ring was selected but the learner device is not CUDA")
                    obs_dim, critic_obs_dim, act_dim = self.dims
                    schema = fastsac_transition_schema(agent.rb.n_obs, agent.rb.n_critic_obs, act_dim)
                    ring_slots = torch.zeros(
                        opts.ring_capacity,
                        per_collector_envs,
                        schema.feature_width,
                        dtype=torch.float32,
                        device=device,
                    )
                    final_store = (
                        FinalObsStorage(
                            opts.ring_capacity, per_collector_envs, agent.rb.n_obs, agent.rb.n_critic_obs, device=device
                        )
                        if self.final_obs_enabled
                        else None
                    )
                    self.rings[j] = GpuIpcTransitionRing(
                        ring,
                        ring_slots,
                        schema,
                        opts.ring_capacity,
                        per_collector_envs,
                        payload_store=final_store,
                    )
                    ring_slots = (ring_slots, final_store)
                self.handshake.ship_ring_slots(collector_id, ring_slots)

            endpoints = [
                CollectorEndpoint(ring=self.rings[j], weight_sender=weight_txs[j]) for j in range(len(weight_txs))
            ]

            learner = Learner(
                agent,
                self.cfg,
                endpoints,
                self.control,
                ddp_rank=self.rank if self.num_learners > 1 else None,
            )
            learner._last_train_gstep = resume_step  # lockstep basis continues from the checkpoint
            learner.publish_weights()  # give every collector an initial policy before it warms up

            stats = LearnerStatsPublisher(
                self.learner_data_queue,
                rank=self.rank,
                interval=self.logging_interval,
                resume_step=resume_step,
                now=time.monotonic(),
            )
            next_save = ((resume_step // self.save_interval) + 1) * self.save_interval if self.save_interval > 0 else 0

            # Startup barrier: report readiness and hold until every worker booted
            # (see CollectorWorker). Weight slots were already shipped and
            # the initial weights published, so collectors blocking on their
            # handshakes complete as soon as every learner reaches this point.
            self.handshake.report_ready("learner", self.rank)
            self.handshake.wait_for_start(self.control)
            if self.control.stop:
                return

            # Each collector runs until its own counter reaches num_iterations; the
            # aggregate (sum) therefore reaches num_iterations * num_collectors.
            total_collector_steps = self.num_iterations * num_collectors
            while not self.control.stop and self.control.collector_steps < total_collector_steps:
                # Progress basis: full num_envs-batch equivalents — the aggregate
                # counter counts per-collector batches of per_collector_envs
                # transitions each, so dividing by num_collectors recovers the
                # sync-trainer "iteration collects num_envs transitions" unit
                # (identical to the raw counter when num_collectors == 1). All
                # ranks read the same shared value.
                step = self.control.collector_steps // num_collectors
                self.control.global_step = step
                t_cycle = time.perf_counter()
                t_drain = t_cycle
                ingested = learner.drain()
                drain_s = time.perf_counter() - t_drain
                if ingested:
                    stats.anchor_record(time.monotonic())
                stats.record_drain(drain_s)
                # One decision path for both topologies: updates are gated on the
                # global progress basis (identical on every DDP rank; the single
                # learner's own position when num_collectors == 1).
                trained = learner.maybe_train(step)
                stats.record_decision(learner._last_train_timing, trained=trained)
                if not trained:
                    # No work is ready: idle sleep is distinct from scheduling
                    # and readiness waits measured inside maybe_train.
                    t_idle = time.perf_counter()
                    time.sleep(opts.idle_sleep_s)
                    stats.record_idle(time.perf_counter() - t_idle)
                stats.record_cycle(time.perf_counter() - t_cycle)
                if stats.due(step):
                    # First payload/update bypass the interval; ring sampling and
                    # metric host conversion happen only at publication boundaries.
                    self._publish_stats(stats, learner, weight_txs, step)

                if is_primary and self.save_interval > 0 and step >= next_save and step > 0:
                    agent.global_step = step
                    learner.wait_ingest()  # checkpoint reads the rb tensors
                    path = Path(self.checkpoint_dir) / f"model_{step:07d}.pt"
                    torch.save(agent.state_dict(), path)
                    checkpoints.record_checkpoint_artifact(
                        Path(self.run_dir),
                        checkpoints.LATEST_TRAINING_STATE,
                        path,
                        checkpoints.TRAINING_STATE,
                        checkpoint_format=self.checkpoint_format,
                    )
                    logger.info("saved checkpoint %s", path)
                    # A notice per save for live metrics, separate from the log-window
                    # payload: this step's payload already went out above, and a save
                    # after the last log window would otherwise never reach the parent.
                    # Never blocks the learner, like the log payloads.
                    if self.notify_checkpoints:
                        try:
                            self.learner_data_queue.put_nowait(
                                {"rank": self.rank, "checkpoint_saved": {"step": step, "path": str(path)}}
                            )
                        except Full:
                            logger.warning("learner data queue full; checkpoint notice for %s dropped", path)
                    next_save += self.save_interval

            # A short or partial last window must reach the parent too.
            self._publish_stats(stats, learner, weight_txs, self.control.collector_steps // num_collectors)

            if self.num_learners > 1:
                # All ranks have consumed the identical global step count, so the
                # collectives inside update() are matched; this barrier aligns
                # teardown so no rank destroys the process group while another is
                # still inside a collective.
                dist.barrier()
            if is_primary:
                # final checkpoint (identical structure to sync fastsac)
                agent.global_step = self.control.collector_steps // num_collectors
                learner.wait_ingest()  # checkpoint reads the rb tensors
                ckpt_path = checkpoints.final_checkpoint_path(self.checkpoint_format, Path(self.run_dir))
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(agent.state_dict(), ckpt_path)
                checkpoints.record_checkpoint_artifact(
                    Path(self.run_dir),
                    checkpoints.LATEST_TRAINING_STATE,
                    ckpt_path,
                    checkpoints.TRAINING_STATE,
                    checkpoint_format=self.checkpoint_format,
                )
                checkpoints.record_checkpoint_artifact(
                    Path(self.run_dir),
                    checkpoints.BEST_POLICY,
                    ckpt_path,
                    checkpoints.POLICY,
                    checkpoint_format=self.checkpoint_format,
                )
                logger.info("saved checkpoint to %s", ckpt_path)
        finally:
            self.control.set_stop()  # tell the collectors to exit, including failed DDP startup
            if self.num_learners > 1 and dist.is_initialized():
                dist.destroy_process_group()

    def _publish_stats(
        self,
        stats: LearnerStatsPublisher,
        learner: Learner,
        weight_txs: list[GpuIpcWeightSender | HostWeightSender],
        step: int,
    ) -> None:
        agent = learner.agent
        stats.publish(
            step,
            now=time.monotonic(),
            warming=step < agent.cfg.learning_starts,
            updates=learner.update_idx,
            buffer_size=agent.rb.num_stored * agent.num_envs,
            buffer_capacity=agent.rb.buffer_size * agent.num_envs,
            # Bare IPC cursors have no size; wrapped rings live in this worker.
            ring_fill=[None if isinstance(ring, RingCursors) else ring.size() for ring in self.all_rings],
            weight_version=max((tx.version for tx in weight_txs), default=None),
            metrics_window=agent.window_metrics,
        )
