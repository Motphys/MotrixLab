# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Live metrics emitted by the FastSAC sync and async trainers.

Canonical scalar keys are shared by live logging, TensorBoard and panel adapters.
The tests protect progress axes, missing observations, lifecycle events and the
live-only system-metrics boundary.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import queue
import re
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.utils.tensorboard
from fastsac_async_mocks import ThreadSpawnContext
from motrix_rl_builtin.fastsac.async_impl.stats import (
    AsyncTrainingStatsAggregator,
    AsyncTrainingStatsSource,
    aggregate_collector_stats,
)
from motrix_rl_builtin.fastsac.wrap import FastSacStepResult

from motrix_env_core.metrics import CollectedMetrics, MetricSummary
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_rl import checkpoints
from motrix_rl.config import CheckpointConfig, LoggingConfig
from motrix_rl.console import TrainingPanelSession
from motrix_rl.contracts import TrainerContext
from motrix_rl.log.collector_stats import CollectorStats
from motrix_rl.log.live import JsonlSink, MotrixLiveLogger
from motrix_rl.log.timing import TimingReport, TimingScope
from motrix_rl.log.training_logger import TrainingLogger
from motrix_rl.log.training_metrics import TrainingMetrics
from motrix_rl.worker import Worker, WorkerError, WorkerHandle, WorkerPlacement, WorkerRuntime

SYNC_TB_TAGS = {
    "throughput/env_steps_per_s",
    "throughput/iterations_per_s",
    "episode/recent_return_mean",
    "episode/recent_length_mean",
    "learner/replay_warming",
    "learner/buffer_size",
    "learner/buffer_capacity",
    "collector/reward_mean",
    "timing/collector",
    "timing/learner",
    "learner/learn_percent",
    "env/height",
    "reward/alive",
    "train/qf_loss",
    "train/actor_loss",
}

ASYNC_TB_TAGS = {
    "throughput/env_steps_per_s",
    "throughput/iterations_per_s",
    "episode/recent_return_mean",
    "episode/recent_length_mean",
    "learner/replay_warming",
    "learner/buffer_size",
    "learner/buffer_capacity",
    "learner/updates_per_s",
    "collector/policy_lag",
    "learner/weight_publishes_per_iteration",
    "collector/ring_fill",
    "learner/weight_version",
    "train/UTD",
    "collector/0/policy_lag",
    "collector/1/policy_lag",
    "collector/0/ring_fill",
    "collector/1/ring_fill",
    *(f"timing/collector[{rank}]{suffix}" for rank in (0, 1) for suffix in ("", "/env_step", "/sync")),
    "timing/learner",
    "learner/learn_percent",
    "env/height",
    "reward/alive",
    "train/qf_loss",
    "train/actor_loss",
}

SYS_KEY = re.compile(r"^sys/(cpu_percent|mem_used_gb|gpu\d+/(util_percent|mem_used_gb))$")


# ---------------------------------------------------------------- shared helpers
class _RecordingSink(JsonlSink):
    """The real jsonl sink, also keeping each record so a test can wait on them."""

    def __init__(self, path) -> None:
        super().__init__(path)
        self.records: list[dict] = []
        self._lock = threading.Lock()

    def write(self, record) -> None:
        super().write(record)
        with self._lock:
            self.records.append(record)

    def count(self, kind: str) -> int:
        with self._lock:
            return sum(1 for record in self.records if record["kind"] == kind)


class _RecordingWriter:
    """SummaryWriter stand-in recording ``(tag, value, step)``."""

    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []

    def add_scalar(self, tag, value, step) -> None:
        self.scalars.append((tag, float(value), int(step)))

    def close(self) -> None:
        pass


def _context(tmp_path, rl_cfg, metrics, *, num_envs, logging_interval, save_interval, resume_from=None):
    (tmp_path / "checkpoints").mkdir(exist_ok=True)
    return TrainerContext(
        run=None,
        env_name="cartpole",
        run_dir=tmp_path,
        checkpoint_dir=tmp_path / "checkpoints",
        sim=None,
        checkpoint_format="pt",
        num_envs=num_envs,
        play_num_envs=1,
        seed=None,
        rl_cfg=rl_cfg,
        logging=LoggingConfig(backend="tensorboard", interval=logging_interval),
        checkpoint=CheckpointConfig(interval=save_interval),
        resume_from=resume_from,
        metrics=metrics,
    )


def _logger(tmp_path) -> tuple[MotrixLiveLogger, _RecordingSink]:
    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    return MotrixLiveLogger("unit-run", jsonl=sink), sink


def _events(sink: _RecordingSink) -> list[tuple[str, int]]:
    return [(record["data"]["name"], record["step"]) for record in sink.records if record["kind"] == "event"]


def _paths(sink: _RecordingSink) -> list[tuple[str, int]]:
    return [
        (record["data"]["path"], record["step"])
        for record in sink.records
        if record["kind"] == "event" and record["data"]["name"] == "checkpoint_saved"
    ]


ROLLOUT_MEANS = {"episode/recent_return_mean", "episode/recent_length_mean"}


def _event(sink: _RecordingSink, name: str) -> dict:
    (record,) = [r for r in sink.records if r["kind"] == "event" and r["data"]["name"] == name]
    return record["data"]


def _assert_live_matches_tensorboard(sink: _RecordingSink, writer: _RecordingWriter) -> None:
    """Live and TensorBoard share observed keys and values, apart from system metrics."""
    log_points: list[tuple[int, dict[str, float]]] = []
    for tag, value, step in writer.scalars:
        if not log_points or log_points[-1][0] != step or tag in log_points[-1][1]:
            log_points.append((step, {}))
        log_points[-1][1][tag] = value
    records = [r for r in sink.records if r["kind"] == "scalars"]
    assert [r["step"] for r in records] == [step for step, _ in log_points]
    for record, (step, tensorboard) in zip(records, log_points):
        live = record["data"]
        assert {key for key in live if not key.startswith("sys/")} == set(tensorboard)
        assert all(SYS_KEY.match(key) for key in live if key.startswith("sys/"))
        for tag, value in tensorboard.items():
            assert live[tag] == (None if math.isnan(value) else pytest.approx(value)), tag


# ---------------------------------------------------------------- sync trainer
class _SyncEnv:
    """Two-step episodes, one reward term and one env metric; rewards turn NaN from step ``diverge_at``."""

    def __init__(self, num_envs: int, diverge_at: int | None = None) -> None:
        self.num_envs = num_envs
        self._t = 0
        self._diverge_at = diverge_at
        self._common_steps = torch.zeros((), dtype=torch.long)

    @property
    def env(self):
        return self

    @property
    def common_steps(self) -> torch.Tensor:
        return self._common_steps

    def set_common_steps(self, steps: int) -> None:
        self._common_steps.fill_(steps)

    @property
    def state(self):
        return self

    def device_context(self):
        return torch.device("cpu")

    def process_metrics(self) -> dict[str, float]:
        return {"height": 0.9}

    def close(self):
        pass

    def stage_frames(self, obs, critic_obs):
        from motrix_env_core.array.env import EnvObs

        return EnvObs({"policy": obs.clone(), "value": critic_obs.clone()})

    def reset(self):
        return torch.zeros(self.num_envs, 2), torch.zeros(self.num_envs, 3)

    def step(self, actions):
        self._t += 1
        self._common_steps.add_(1)
        n = self.num_envs
        diverged = self._diverge_at is not None and self._t >= self._diverge_at
        return FastSacStepResult(
            obs=torch.zeros(n, 2),
            critic_obs=torch.zeros(n, 3),
            reward=torch.full((n,), math.nan if diverged else 1.0),
            terminated=torch.full((n,), self._t % 2 == 0),
            truncated=torch.zeros(n, dtype=torch.bool),
            info={"Reward": {"alive": torch.full((n,), 0.5)}, "metrics": {"height": 0.9}},
        )


class _SyncAgent:
    """The agent primitives the sync loop orchestrates."""

    def __init__(self, num_envs: int, learning_starts: int) -> None:
        self.cfg = SimpleNamespace(learning_starts=learning_starts, num_updates=1)
        self.device = torch.device("cpu")
        self.num_envs = num_envs
        self.act_dim = 1
        self.actor = SimpleNamespace(action_scale=torch.ones(1), action_bias=torch.zeros(1))
        self.rb = SimpleNamespace(extend=lambda *columns: None, num_stored=0, buffer_size=4)
        self.global_step = 0
        self.window_metrics = SimpleNamespace(stats_and_reset=lambda: {"qf_loss": 0.25, "actor_loss": -1.5})

    def set_train_mode(self) -> None:
        pass

    def act(self, obs, deterministic):
        return torch.zeros(self.num_envs, 1)

    def update(self, num_updates) -> None:
        pass

    def state_dict(self):
        return {"global_step": self.global_step}

    def load_state_dict(self, state, load_optimizers=False) -> None:
        self.global_step = state["global_step"]


def _train_sync(tmp_path, monkeypatch, *, resume_from=None, diverge_at=None, logging_interval=2):
    from motrix_rl_builtin.fastsac.sync.train import Trainer

    writer = _RecordingWriter()
    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", lambda **kwargs: writer)
    num_envs = 3
    monkeypatch.setattr(
        "motrix_rl_builtin.fastsac.sync.train.FastSacEnvWrap", lambda *args, **kwargs: _SyncEnv(num_envs, diverge_at)
    )
    monkeypatch.setattr(Trainer, "_make_agent", lambda self, env: _SyncAgent(num_envs, learning_starts=3))
    rl_cfg = SimpleNamespace(device="cpu", trainer=SimpleNamespace(num_learning_iterations=8))
    metrics, sink = _logger(tmp_path)
    context = _context(
        tmp_path,
        rl_cfg,
        metrics,
        num_envs=num_envs,
        logging_interval=logging_interval,
        save_interval=4,
        resume_from=resume_from,
    )

    Trainer(context=context).train()
    return sink, writer


def test_sync_trainer_emits_tensorboard_tags_as_live_scalars(tmp_path, monkeypatch):
    sink, writer = _train_sync(tmp_path, monkeypatch)

    scalars = [r for r in sink.records if r["kind"] == "scalars"]
    assert [r["step"] for r in scalars] == [2, 4, 6, 8]
    # Steps count completed batches, including the final batch.
    assert [r["axes"]["env_steps"] for r in scalars] == [6, 12, 18, 24]
    assert {tag for tag, _, _ in writer.scalars} == SYNC_TB_TAGS
    _assert_live_matches_tensorboard(sink, writer)


@pytest.mark.parametrize("interval", [0, 3, 100])
def test_sync_trainer_logs_final_completed_batch_without_duplicate(tmp_path, monkeypatch, interval):
    sink, _ = _train_sync(tmp_path, monkeypatch, logging_interval=interval)
    records = [record for record in sink.records if record["kind"] == "scalars"]
    steps = [record["step"] for record in records]
    assert steps[-1] == 8
    assert len(steps) == len(set(steps))
    assert records[-1]["axes"]["env_steps"] == 24


def test_sync_observations_follow_training_cadence_independently_of_output(tmp_path, monkeypatch):
    drained_steps = []
    original_agent_init = _SyncAgent.__init__
    original_log_init = TrainingLogger.__init__

    def agent_init(self, num_envs, learning_starts):
        original_agent_init(self, num_envs, learning_starts=0)

        def drain():
            drained_steps.append(self.global_step)
            return {"qf_loss": float(self.global_step)}

        self.window_metrics = SimpleNamespace(stats_and_reset=drain)

    def log_init(self, *args, **kwargs):
        # A sink can choose a slower output cadence without delaying observations.
        kwargs["interval"] = 100
        original_log_init(self, *args, **kwargs)

    monkeypatch.setattr(_SyncAgent, "__init__", agent_init)
    monkeypatch.setattr(TrainingLogger, "__init__", log_init)
    sink, _ = _train_sync(tmp_path, monkeypatch, logging_interval=3)

    assert drained_steps == [3, 6, 8]
    records = [record for record in sink.records if record["kind"] == "scalars"]
    assert [record["step"] for record in records] == [8]
    assert records[0]["data"]["train/qf_loss"] == 8.0


def test_sync_trainer_emits_lifecycle_events(tmp_path, monkeypatch):
    sink, _ = _train_sync(tmp_path, monkeypatch)

    assert _events(sink) == [
        ("run_started", 0),
        ("warmup_done", 4),  # learning_starts iterations in
        ("checkpoint_saved", 4),
        ("checkpoint_saved", 8),
    ]
    assert _paths(sink) == [
        (str(tmp_path / "checkpoints" / "model_0000004.pt"), 4),
        (str(checkpoints.final_checkpoint_path("pt", tmp_path)), 8),
    ]


def test_sync_trainer_omits_missing_rollout_means(tmp_path, monkeypatch):
    sink, writer = _train_sync(tmp_path, monkeypatch, logging_interval=1)

    # Missing observations are absent in both outputs, not nonfinite samples.
    assert not any(tag in ROLLOUT_MEANS and step == 1 for tag, _, step in writer.scalars)
    first = next(r for r in sink.records if r["kind"] == "scalars")
    assert first["step"] == 1 and not ROLLOUT_MEANS & set(first["data"])
    assert "nonfinite" not in {name for name, _ in _events(sink)}


def test_sync_trainer_flags_a_real_divergence(tmp_path, monkeypatch):
    sink, _ = _train_sync(tmp_path, monkeypatch, diverge_at=4)

    nonfinite = {
        r["data"]["key"]: r["step"] for r in sink.records if r["kind"] == "event" and r["data"]["name"] == "nonfinite"
    }
    # Episodes ending at env step 4 and later carry NaN returns (logged at global_step 4).
    assert nonfinite["episode/recent_return_mean"] == 4


def test_sync_trainer_reports_resume(tmp_path, monkeypatch):
    resume_from = tmp_path / "resume.pt"
    torch.save({"global_step": 4}, resume_from)

    sink, _ = _train_sync(tmp_path, monkeypatch, resume_from=str(resume_from))

    assert _event(sink, "resumed") == {"name": "resumed", "path": str(resume_from), "global_step": 4}
    assert _events(sink) == [
        ("resumed", 4),
        ("run_started", 4),
        ("warmup_done", 8),  # warmup restarts on resume: the replay buffer is empty
        ("checkpoint_saved", 8),
    ]
    assert [(r["step"], r["axes"]["env_steps"]) for r in sink.records if r["kind"] == "scalars"] == [(6, 18), (8, 24)]


# ---------------------------------------------------------------- async trainer (parent process)
NUM_ENVS = 6
NUM_COLLECTORS = 2
LEARNING_STARTS = 20


class _FastTime:
    """``time`` for the async trainer module, running faster so its throttles and sleeps stay short."""

    def __init__(self, speedup: float) -> None:
        self._origin = time.time()
        self._speedup = speedup

    def monotonic(self) -> float:
        return self._origin + (time.time() - self._origin) * self._speedup

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds / self._speedup)

    @staticmethod
    def perf_counter() -> float:
        return time.perf_counter()


class _ProbeEnv:
    observation_spec = ObservationSpec(
        {
            "policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (2,))),
            "value": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (3,))),
        }
    )
    env = SimpleNamespace(
        observation_spec=observation_spec,
        action_space=gym.spaces.Box(-1.0, 1.0, (1,)),
    )

    def reset(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(1, 2), torch.zeros(1, 3)

    def close(self) -> None:
        pass


class _Stage(NamedTuple):
    """One scripted learner stage.

    The learner moves the per-collector step counters to ``steps``, publishes a
    window of collector snapshots (``episodes`` finished per collector, rollout
    means ``mean_return``) and, if ``payload``, a learner payload, then saves
    one periodic checkpoint per entry of ``saves``. That is the real learner
    order: the payload of a step goes out before that step's checkpoint.
    """

    steps: tuple[int, int]
    saves: tuple[int, ...] = ()
    payload: bool = True
    episodes: int = 2
    mean_return: float = 1.5
    updates: int | None = None


def _snapshot(collector_id: int, stage: _Stage) -> CollectorStats:
    no_episode = stage.episodes == 0
    return CollectorStats(
        collector_id=collector_id,
        mean_return=None if no_episode else stage.mean_return,
        mean_episode_length=None if no_episode else 12.0,
        episodes=stage.episodes,
        reward_terms={"alive": 0.5},
        env_metrics=CollectedMetrics(gauges={"height": 0.9}),
        diagnostics={"policy_lag": collector_id + 1},
        timings=TimingReport(
            (
                TimingScope(
                    "collector",
                    0.002,
                    1,
                    (
                        TimingScope("env_step", 0.001, 1),
                        TimingScope("sync", 0.0005, 1, (TimingScope("wait_writer", 0.0002, 1),)),
                    ),
                ),
            )
        ),
    )


def _payload(step: int) -> dict:
    warming = step < LEARNING_STARTS
    return {
        "rank": 0,
        "updates": 2 * step,
        "training_started": True,
        "metrics": None if warming else {"qf_loss": 0.25, "actor_loss": -1.5},
        "learn_ms": 1.0,
        "learn_pct": 40.0,
        "learner_timing": TimingReport((TimingScope("learner", 0.001, 1),)),
        "buffer_size": 6,
        "buffer_capacity": 12,
        "ring_fill": [1, 2],
        "weight_version": step,
    }


class _Workers:
    """Scripted learner and collectors.

    The learner drives each ``_Stage`` and, after each payload, waits until
    the parent has logged it live (or, with ``live=False``, taken it off the
    queue). After the last stage it either
    writes the final checkpoint and exits cleanly, or makes ``crash_collector``
    report a traceback and exit with code 1.
    """

    def __init__(
        self,
        sink: _RecordingSink,
        stages,
        *,
        logging_interval: int = 10,
        crash_collector: int | None = None,
        live: bool = True,
    ) -> None:
        from motrix_rl_builtin.fastsac.async_impl.worker import CollectorWorker, LearnerWorker

        self.sink = sink
        self.stages = stages
        self.crash_collector = crash_collector
        self.live = live
        self.logging_interval = logging_interval
        self.exitcodes: dict[int, int] = {}
        self.ctx = ThreadSpawnContext({LearnerWorker: self.learner, CollectorWorker: self.collector})

    def start(
        self,
        task: Worker,
        ctx: ThreadSpawnContext,
        *,
        name: str,
        placement: WorkerPlacement,
        runtime: WorkerRuntime,
    ) -> WorkerHandle:
        error_rx, error_tx = mp.Pipe(duplex=False)
        process = ctx.Process(
            target=task.run,
            args=(task, placement, name, runtime, error_rx, error_tx),
            name=name,
        )
        process.start()
        return WorkerHandle(process, name=name, placement=placement, errors=error_rx)

    def learner(self, process) -> int:
        args = process.arguments
        control, handshake = args["control"], args["handshake"]
        handshake.report_ready("learner", 0)
        handshake.wait_for_start(control)
        collectors = [p.arguments for p in self.ctx.processes if p is not process]
        logged = self.sink.count("scalars")
        expected_logs = logged
        for stage in self.stages:
            for collector_id, target in enumerate(stage.steps):
                while control.collector_steps_at(collector_id) < target:
                    control.inc_collector_steps(collector_id)
            for collector in collectors:
                collector["collector_data_queue"].put(_snapshot(collector["collector_id"], stage))
            if stage.payload:
                payload = _payload(control.collector_steps // NUM_COLLECTORS)
                if stage.updates is not None:
                    payload["updates"] = stage.updates
                    payload["training_started"] = stage.updates > 0
                args["learner_data_queue"].put(payload)
                if payload["updates"] == 0:
                    self._wait_until(lambda: args["learner_data_queue"].empty() or control.stop)
                    continue
                if self.live and (control.collector_steps // NUM_COLLECTORS) % self.logging_interval == 0:
                    expected_logs += 1
                    self._wait_until(lambda: self.sink.count("scalars") >= expected_logs or control.stop)
                else:
                    self._wait_until(lambda: args["learner_data_queue"].empty() or control.stop)
            for step in stage.saves:
                checkpoint_path = str(Path(args["checkpoint_dir"]) / f"model_{step:07d}.pt")
                args["learner_data_queue"].put({"rank": 0, "checkpoint_saved": {"step": step, "path": checkpoint_path}})
        if self.crash_collector is not None:
            self.exitcodes[self.crash_collector] = 1
            self._wait_until(lambda: control.stop)
            return 0
        final_path = checkpoints.final_checkpoint_path("pt", args["run_dir"])
        final_path.parent.mkdir(parents=True, exist_ok=True)
        final_path.write_bytes(b"")
        return 0

    @staticmethod
    def _wait_until(predicate, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                raise AssertionError("scripted worker synchronization timed out")
            time.sleep(0.005)

    def collector(self, process) -> int:
        args = process.arguments
        control, handshake, collector_id = args["control"], args["handshake"], args["collector_id"]
        handshake.report_ready("collector", collector_id)
        handshake.wait_for_start(control)
        self._wait_until(lambda: control.stop or collector_id in self.exitcodes)
        exitcode = self.exitcodes.get(collector_id, 0)
        if exitcode:
            runtime = process.args[3]
            runtime.log_path.parent.mkdir(parents=True, exist_ok=True)
            runtime.log_path.write_text("Traceback: boom\n")
            process.args[5].send_bytes(b"Traceback: boom\n")
        return exitcode


def _train_async(
    tmp_path,
    monkeypatch,
    workers: _Workers,
    *,
    num_iterations: int,
    logging_interval: int = 10,
    resume_from=None,
    live=True,
):
    from motrix_rl_builtin.fastsac.async_impl import train as async_train

    from motrix_rl.topology import AsyncTrainerTopology, ChannelSpec, CollectorInfo, LearnerInfo

    cpu = torch.device("cpu")
    topology = AsyncTrainerTopology(
        learners=(LearnerInfo(rank=0, device=cpu, numa_node=None, cpus=()),),
        collectors=tuple(CollectorInfo(i, NUM_ENVS // NUM_COLLECTORS, cpu, None, ()) for i in range(NUM_COLLECTORS)),
        transition_channels=tuple(ChannelSpec(i, i, 0) for i in range(NUM_COLLECTORS)),
        weight_channels=tuple(ChannelSpec(i, 0, i) for i in range(NUM_COLLECTORS)),
    )
    writer = _RecordingWriter()
    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", lambda **kwargs: writer)
    monkeypatch.setattr(async_train, "time", _FastTime(10.0))
    monkeypatch.setattr(async_train, "mp", SimpleNamespace(get_context=lambda method: workers.ctx))
    monkeypatch.setattr(async_train, "resolve_async_trainer_topology", lambda *args, **kwargs: topology)
    monkeypatch.setattr(async_train, "with_fastsac_transports", lambda layout, *_: layout)
    monkeypatch.setattr(async_train, "actor_param_numel", lambda *args: 0)
    monkeypatch.setattr(
        async_train.CollectorWorker,
        "start",
        lambda task, ctx, **kwargs: workers.start(task, ctx, **kwargs),
    )
    monkeypatch.setattr(
        async_train.LearnerWorker,
        "start",
        lambda task, ctx, **kwargs: workers.start(task, ctx, **kwargs),
    )
    monkeypatch.setattr(async_train, "build_env", lambda *args, **kwargs: _ProbeEnv())
    (tmp_path / "metadata.json").write_text("{}")
    rl_cfg = SimpleNamespace(
        device="cpu",
        agent=SimpleNamespace(batch_size=8, learning_starts=LEARNING_STARTS),
        trainer=SimpleNamespace(
            num_learning_iterations=num_iterations,
            async_options=SimpleNamespace(
                num_collectors=NUM_COLLECTORS,
                num_learners=1,
                cpus_per_collector=None,
                collector_cpu_cores=None,
                learner_cpu_cores=None,
                learner_devices=None,
                collector_inference_device="cpu",
                ring_capacity=2,
                utd_mode="strict",
            ),
        ),
    )
    metrics = MotrixLiveLogger("unit-run", jsonl=workers.sink) if live else MotrixLiveLogger.disabled()
    context = _context(
        tmp_path,
        rl_cfg,
        metrics,
        num_envs=NUM_ENVS,
        logging_interval=logging_interval,
        save_interval=0,
        resume_from=resume_from,
    )
    return async_train.Trainer(context=context), writer


@pytest.mark.parametrize("cpus", [tuple(range(16)), tuple(range(4, 12))])
def test_async_topology_accepts_resolved_worker_cpu_budget(tmp_path, monkeypatch, cpus):
    from dataclasses import replace

    from motrix_rl_builtin.fastsac.async_impl import train as async_train

    monkeypatch.setattr(sys.modules[__name__], "NUM_COLLECTORS", 1)
    from motrix_rl.cpu_scheduling import CpuSchedulingCfg

    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    workers = _Workers(sink, [_Stage((10,), updates=0)])
    trainer, _ = _train_async(tmp_path, monkeypatch, workers, num_iterations=10)
    trainer._context = replace(trainer._context, cpu_scheduling=CpuSchedulingCfg("topology"))
    resolve = async_train.resolve_async_trainer_topology
    topology = resolve()
    topology = replace(
        topology,
        learners=tuple(replace(role, cpus=cpus) for role in topology.learners),
        collectors=tuple(replace(role, cpus=cpus) for role in topology.collectors),
    )
    monkeypatch.setattr(async_train, "resolve_async_trainer_topology", lambda *args, **kwargs: topology)
    trainer.train()
    assert checkpoints.final_checkpoint_path("pt", tmp_path).exists()
    assert all(tuple(process.args[1].cpus) == cpus for process in workers.ctx.processes)


def test_async_topology_passes_scheduling_to_each_collector_only(tmp_path, monkeypatch):
    from dataclasses import replace

    from motrix_rl.cpu_scheduling import CpuSchedulingCfg

    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    workers = _Workers(sink, [_Stage((10, 10), updates=0)])
    trainer, _ = _train_async(tmp_path, monkeypatch, workers, num_iterations=10)
    trainer._context = replace(trainer._context, cpu_scheduling=CpuSchedulingCfg("topology"))
    trainer.train()
    collectors = [process for process in workers.ctx.processes if "collector" in process.name]
    learners = [process for process in workers.ctx.processes if "learner" in process.name]
    assert len(collectors) == NUM_COLLECTORS
    assert all(process.args[3].cpu_scheduling == CpuSchedulingCfg("topology") for process in collectors)
    assert all(process.args[3].cpu_scheduling is None for process in learners)


def test_async_panel_waits_for_first_learner_update(tmp_path, monkeypatch):
    from motrix_rl_builtin.fastsac.async_impl import train as async_train

    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    workers = _Workers(sink, [_Stage((10, 10), updates=0), _Stage((20, 20))])
    trainer, _ = _train_async(tmp_path, monkeypatch, workers, num_iterations=30)
    panels = []
    monkeypatch.setattr(
        async_train.TrainingPanelSession,
        "_draw",
        lambda self, stats: panels.append(stats),
    )

    trainer.train()

    assert panels
    assert all(panel.iteration >= 20 for panel in panels)


def test_async_run_can_finish_without_any_training_update(tmp_path, monkeypatch):
    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    workers = _Workers(sink, [_Stage((10, 10), updates=0)])
    trainer, _ = _train_async(tmp_path, monkeypatch, workers, num_iterations=10)

    trainer.train()

    assert checkpoints.final_checkpoint_path("pt", tmp_path).exists()


def test_async_shutdown_consumes_collector_tail_before_joining_producer(tmp_path, monkeypatch):
    class TailWorkers(_Workers):
        def collector(self, process) -> int:
            args = process.arguments
            control, handshake = args["control"], args["handshake"]
            handshake.report_ready("collector", args["collector_id"])
            handshake.wait_for_start(control)
            self._wait_until(lambda: control.stop)
            snapshot = _snapshot(args["collector_id"], _Stage((12, 12)))
            snapshot = replace(snapshot, env_metrics=CollectedMetrics(episodes={"tail": MetricSummary(7.0, 1)}))
            args["collector_data_queue"].put(snapshot)
            # Model a Queue feeder waiting for the pipe to be consumed. Joining
            # the producer before draining would require forced termination.
            self._wait_until(lambda: args["collector_data_queue"].empty(), timeout=2.0)
            return 0

    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    workers = TailWorkers(sink, [_Stage((12, 12))])
    trainer, writer = _train_async(tmp_path, monkeypatch, workers, num_iterations=12)
    trainer.train()
    tails = [value for tag, value, _ in writer.scalars if tag == "env/episode/tail"]
    assert tails == [7.0]
    assert all(process.exitcode == 0 for process in workers.ctx.processes)


@pytest.mark.parametrize("interrupt_handoff,fail_final_output", [(False, False), (True, False), (True, True)])
def test_warmup_stop_delivers_tail_and_checkpoint_before_training_ready(
    tmp_path, monkeypatch, interrupt_handoff, fail_final_output
):
    from motrix_rl_builtin.fastsac.async_impl import train as async_train

    tail_queued = threading.Event()
    handoff_interrupted = threading.Event()

    class WarmupWorkers(_Workers):
        def learner(self, process) -> int:
            args = process.arguments
            control, handshake = args["control"], args["handshake"]
            handshake.report_ready("learner", args["rank"])
            handshake.wait_for_start(control)
            for collector_id in range(NUM_COLLECTORS):
                for _ in range(12):
                    control.inc_collector_steps(collector_id)
            payload = _payload(12)
            payload.update(training_started=False, updates=0, metrics=None)
            args["learner_data_queue"].put(payload)
            args["learner_data_queue"].put({"rank": 0, "checkpoint_saved": {"step": 12, "path": "warmup.pt"}})
            control.set_stop()
            if interrupt_handoff:
                self._wait_until(handoff_interrupted.is_set)
            return 0

        def collector(self, process) -> int:
            args = process.arguments
            control, handshake = args["control"], args["handshake"]
            handshake.report_ready("collector", args["collector_id"])
            handshake.wait_for_start(control)
            self._wait_until(lambda: control.stop)
            snapshot = _snapshot(args["collector_id"], _Stage((12, 12)))
            args["collector_data_queue"].put(
                replace(snapshot, env_metrics=CollectedMetrics(episodes={"tail": MetricSummary(7.0, 1)}))
            )
            tail_queued.set()
            return 0

    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    workers = WarmupWorkers(sink, [])
    trainer, writer = _train_async(tmp_path, monkeypatch, workers, num_iterations=100)
    if interrupt_handoff:
        original_sleep = async_train.time.sleep
        raised = False

        def sleep(seconds):
            nonlocal raised
            if threading.current_thread() is threading.main_thread() and tail_queued.is_set() and not raised:
                raised = True
                handoff_interrupted.set()
                raise KeyboardInterrupt
            original_sleep(seconds)

        monkeypatch.setattr(async_train.time, "sleep", sleep)
        if fail_final_output:
            original_flush = TrainingLogger.flush

            def flush(self, *, force=False):
                original_flush(self, force=force)
                raise RuntimeError("final output failed")

            monkeypatch.setattr(TrainingLogger, "flush", flush)
        with pytest.raises(KeyboardInterrupt):
            trainer.train()
    else:
        trainer.train()
    assert [value for tag, value, _ in writer.scalars if tag == "env/episode/tail"] == [7.0]
    assert _events(sink).count(("checkpoint_saved", 12)) == 1
    assert all(process.exitcode == 0 for process in workers.ctx.processes)


def test_async_learner_updates_rate_reports_zero_after_training_stalls(monkeypatch):
    from motrix_rl_builtin.fastsac.async_impl import stats as async_stats

    monkeypatch.setattr(async_stats, "time", SimpleNamespace(monotonic=iter((0.0, 1.0, 2.0, 3.0)).__next__))
    control = SimpleNamespace(collector_steps=20)
    collector_queue = queue.Queue()
    learner_queue = queue.Queue()
    collector_queue.put(_snapshot(0, _Stage((20, 20))))
    learner_queue.put(_payload(20))
    source = AsyncTrainingStatsSource(
        collector_data_queues=[collector_queue],
        learner_data_queue=learner_queue,
        control=control,
        num_envs=1,
        num_collectors=1,
        num_learners=1,
        num_iterations=30,
        resume_step=0,
        per_collector_stats={0: None},
        learner_payloads={0: None},
    )
    aggregator = AsyncTrainingStatsAggregator(learning_starts=0)

    first = aggregator.collect(source)
    second = aggregator.collect(source)
    stalled = aggregator.collect(source)

    assert first is not None
    assert second is not None
    assert stalled is not None
    assert stalled.scalars["learner/updates_per_s"] == 0.0
    assert stalled.scalars["learner/replay_warming"] == 0.0


def test_async_trainer_emits_tensorboard_tags_events_and_collector_env_steps(tmp_path, monkeypatch):
    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    # Uneven collectors in the first stage: 21 batches -> step 10, but 21 * 3 env steps.
    workers = _Workers(sink, [_Stage((11, 10)), _Stage((20, 20), saves=(20,)), _Stage((40, 40))])
    trainer, writer = _train_async(tmp_path, monkeypatch, workers, num_iterations=40)

    trainer.train()

    scalars = [r for r in sink.records if r["kind"] == "scalars"]
    assert sorted({r["step"] for r in scalars}) == [10, 20, 40]
    # env_steps = collector_steps * (num_envs // num_collectors), as performance.total_env_steps
    collector_steps = {10: 21, 20: 40, 40: 80}
    assert all(r["axes"]["env_steps"] == collector_steps[r["step"]] * 3 for r in scalars)
    assert {tag for tag, _, _ in writer.scalars} == ASYNC_TB_TAGS
    _assert_live_matches_tensorboard(sink, writer)

    # The checkpoint notice and the step-20 payload can land in one drain: their order is not fixed.
    assert sorted(_events(sink), key=lambda event: event[1]) in (
        [("run_started", 0), ("warmup_done", 20), ("checkpoint_saved", 20), ("checkpoint_saved", 40)],
        [("run_started", 0), ("checkpoint_saved", 20), ("warmup_done", 20), ("checkpoint_saved", 40)],
    )
    assert _event(sink, "run_started")["workers"] == NUM_COLLECTORS + 1
    assert _paths(sink) == [
        (str(tmp_path / "checkpoints" / "model_0000020.pt"), 20),
        (str(checkpoints.final_checkpoint_path("pt", tmp_path)), 40),
    ]

    # The logger holds a thread and locks: it must never be pickled into a worker.
    assert len(workers.ctx.processes) == NUM_COLLECTORS + 1
    for process in workers.ctx.processes:
        values = (*process.args, *process.arguments.values())
        assert not any(isinstance(value, (MotrixLiveLogger, TrainerContext)) for value in values), process.name


def test_async_logging_progress_tracks_repeated_and_skipped_polls(tmp_path):
    metrics, sink = _logger(tmp_path)
    training_log = TrainingLogger(tmp_path, metrics, interval=10, initial_iteration=10, initial_env_steps=60)
    session = TrainingPanelSession.open(title="test")
    panel = session.metrics_panel(
        total_iterations=50,
        initial_iteration=training_log.iteration,
        initial_env_steps=training_log.env_steps,
        reductions=training_log.reductions,
        default_reduction=training_log.default_reduction,
    )
    training_metrics = TrainingMetrics(
        [training_log, panel],
        initial_iteration=training_log.iteration,
        initial_env_steps=training_log.env_steps,
    )
    control = SimpleNamespace(collector_steps=22)
    source = AsyncTrainingStatsSource(
        collector_data_queues=[],
        learner_data_queue=queue.Queue(),
        control=control,
        num_envs=6,
        num_collectors=2,
        num_learners=1,
        num_iterations=50,
        resume_step=10,
        per_collector_stats={0: _snapshot(0, _Stage((11, 11))), 1: _snapshot(1, _Stage((11, 11)))},
        learner_payloads={0: _payload(11)},
    )
    aggregator = AsyncTrainingStatsAggregator(learning_starts=0)
    try:
        for collector_steps, expected in ((22, (11, 66)), (22, (11, 66)), (23, (11, 69)), (35, (17, 105))):
            control.collector_steps = collector_steps
            sample = aggregator.collect(source)
            assert sample is not None and sample.scalars
            training_metrics.record(sample.scalars)
            training_metrics.advance(
                iterations=sample.step - training_metrics.iteration,
                env_steps=sample.env_steps - training_metrics.env_steps,
            )
            training_metrics.flush()
            assert (training_log.iteration, training_log.env_steps) == expected
        training_metrics.event("progress_observed")
    finally:
        session.close()
        training_log.close()
    assert _events(sink) == [("progress_observed", 17)]


def test_async_weight_publish_rate_uses_observation_baseline(monkeypatch):
    from motrix_rl_builtin.fastsac.async_impl import stats as async_stats

    monkeypatch.setattr(async_stats, "time", SimpleNamespace(monotonic=iter((0.0, 1.0, 2.0, 3.0)).__next__))
    control = SimpleNamespace(collector_steps=10)
    collector_queue = queue.Queue()
    learner_queue = queue.Queue()
    collector_queue.put(_snapshot(0, _Stage((10, 10))))
    learner_queue.put(_payload(10))
    source = AsyncTrainingStatsSource(
        collector_data_queues=[collector_queue],
        learner_data_queue=learner_queue,
        control=control,
        num_envs=1,
        num_collectors=1,
        num_learners=1,
        num_iterations=40,
        resume_step=0,
        per_collector_stats={0: None},
        learner_payloads={0: None},
    )
    aggregator = AsyncTrainingStatsAggregator(learning_starts=0)

    first = aggregator.collect(source)
    assert first is not None and first.scalars

    control.collector_steps = 15
    source.learner_payloads[0] = _payload(15)
    middle = aggregator.collect(source)
    assert middle is not None and middle.scalars

    control.collector_steps = 20
    source.learner_payloads[0] = _payload(20)
    final = aggregator.collect(source)
    assert final is not None and final.scalars
    assert final.scalars["learner/weight_publishes_per_iteration"] == 1.0


@pytest.mark.parametrize("live", [True, False])
def test_learner_sends_checkpoint_notices_only_for_live_metrics(tmp_path, monkeypatch, live):
    # A notice is a put on the learner's hot loop; without live metrics nothing reads it.
    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    workers = _Workers(sink, [_Stage((20, 20))], live=live)
    trainer, _ = _train_async(tmp_path, monkeypatch, workers, num_iterations=20, live=live)

    trainer.train()

    (learner,) = [process for process in workers.ctx.processes if "learner" in process.name]
    assert learner.arguments["notify_checkpoints"] is live


def test_async_trainer_reports_worker_crash(tmp_path, monkeypatch):
    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    workers = _Workers(sink, [_Stage((11, 10))], crash_collector=1)
    trainer, _ = _train_async(tmp_path, monkeypatch, workers, num_iterations=40)

    with pytest.raises(WorkerError, match="collector-1"):
        trainer.train()

    crash = _event(sink, "worker_crashed")
    assert crash == {
        "name": "worker_crashed",
        "worker": "fastsac-async-collector-1",
        "exitcode": 1,
        "error_log": "logs/collector1.log",
    }
    assert (tmp_path / crash["error_log"]).read_text() == "Traceback: boom\n"
    assert "checkpoint_saved" not in {name for name, _ in _events(sink)}


def test_async_trainer_reports_resume(tmp_path, monkeypatch):
    resume_from = tmp_path / "resume.pt"
    torch.save({"global_step": 10}, resume_from)
    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    workers = _Workers(sink, [_Stage((20, 20))])
    trainer, _ = _train_async(tmp_path, monkeypatch, workers, num_iterations=20, resume_from=str(resume_from))

    trainer.train()

    assert _event(sink, "resumed") == {"name": "resumed", "path": str(resume_from), "global_step": 10}
    assert _events(sink)[:3] == [("resumed", 10), ("run_started", 10), ("warmup_done", 20)]
    assert {(r["step"], r["axes"]["env_steps"]) for r in sink.records if r["kind"] == "scalars"} == {(20, 120)}


def test_async_trainer_emits_live_scalars_without_tensorboard(tmp_path, monkeypatch):
    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    workers = _Workers(sink, [_Stage((11, 10)), _Stage((20, 20))])
    trainer, _ = _train_async(tmp_path, monkeypatch, workers, num_iterations=20)

    def _unavailable(**kwargs):
        raise ImportError("tensorboard is not installed")

    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", _unavailable)
    trainer.train()

    scalars = [r for r in sink.records if r["kind"] == "scalars"]
    assert sorted({r["step"] for r in scalars}) == [10, 20]
    assert {"episode/recent_return_mean", "train/qf_loss"} <= set(scalars[-1]["data"])


def test_async_trainer_reports_checkpoints_saved_after_the_last_log_window(tmp_path, monkeypatch):
    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    # Real learner order: the step-10 payload goes out before the step-10 save, then two more
    # saves land after it and the loop ends before the next log window (step 20) is reached.
    workers = _Workers(sink, [_Stage((10, 10), saves=(10,)), _Stage((14, 14), saves=(12, 14), payload=False)])
    trainer, _ = _train_async(tmp_path, monkeypatch, workers, num_iterations=15)

    trainer.train()

    records = [record for record in sink.records if record["kind"] == "scalars"]
    assert records[-1]["step"] == 14
    assert records[-1]["axes"]["env_steps"] == 84
    checkpoint_dir = tmp_path / "checkpoints"
    assert _paths(sink) == [
        (str(checkpoint_dir / "model_0000010.pt"), 10),
        (str(checkpoint_dir / "model_0000012.pt"), 12),
        (str(checkpoint_dir / "model_0000014.pt"), 14),
        (str(checkpoints.final_checkpoint_path("pt", tmp_path)), 14),
    ]


def test_collector_aggregation_keeps_real_nan_among_finite_observations():
    stats = aggregate_collector_stats(
        {
            0: _snapshot(0, _Stage((10, 10), mean_return=1.0)),
            1: _snapshot(1, _Stage((10, 10), mean_return=math.nan)),
        }
    )
    assert math.isnan(stats.mean_return)


def test_async_trainer_omits_missing_rollout_means(tmp_path, monkeypatch):
    sink = _RecordingSink(tmp_path / "metrics.jsonl")
    stages = [
        _Stage((10, 10), episodes=0),  # nothing finished yet: missing means
        _Stage((20, 20)),
        _Stage((30, 30), mean_return=math.nan),  # a real divergence
    ]
    workers = _Workers(sink, stages)
    trainer, writer = _train_async(tmp_path, monkeypatch, workers, num_iterations=30)

    trainer.train()

    _assert_live_matches_tensorboard(sink, writer)
    scalars = {r["step"]: r["data"] for r in sink.records if r["kind"] == "scalars"}
    assert not ROLLOUT_MEANS & set(scalars[10])
    assert scalars[20]["episode/recent_return_mean"] == pytest.approx(1.5)
    nonfinite = [
        (r["data"]["key"], r["step"]) for r in sink.records if r["kind"] == "event" and r["data"]["name"] == "nonfinite"
    ]
    assert nonfinite == [("episode/recent_return_mean", 30)]


@pytest.mark.parametrize("resume_step", [0, 100])
def test_async_update_rate_baselines_first_observation_not_historical_updates(monkeypatch, resume_step):
    from motrix_rl_builtin.fastsac.async_impl import stats as async_stats

    monkeypatch.setattr(async_stats, "time", SimpleNamespace(monotonic=iter((1.0, 3.0)).__next__))
    step = resume_step + 10
    control = SimpleNamespace(collector_steps=step)
    source = AsyncTrainingStatsSource(
        collector_data_queues=[],
        learner_data_queue=queue.Queue(),
        control=control,
        num_envs=1,
        num_collectors=1,
        num_learners=1,
        num_iterations=step + 20,
        resume_step=resume_step,
        per_collector_stats={0: _snapshot(0, _Stage((step, step)))},
        learner_payloads={0: _payload(step)},
    )
    aggregator = AsyncTrainingStatsAggregator(learning_starts=0)
    first = aggregator.collect(source)
    assert first.scalars
    assert "learner/updates_per_s" not in first.scalars
    control.collector_steps += 10
    source.learner_payloads[0] = _payload(step + 10)
    second = aggregator.collect(source)
    assert second.scalars["learner/updates_per_s"] == 10.0
