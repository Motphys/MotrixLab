# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Async topology smoke: spawned CPU collector feeding the learner ring."""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from _helpers import make_toy
from _supermimic_toy import ToyEnvCfg
from _supermimic_toy import register as register_toy
from motrix_rl_supermimic.collector import CollectorWorker
from motrix_rl_supermimic.config import AgentCfg, CollectorCfg, SuperMimicCfg, TrainerCfg
from motrix_rl_supermimic.imagined_task import ImaginedTask
from rich.console import Console

from motrix_rl import checkpoints, runs
from motrix_rl.config import LoggingConfig
from motrix_rl.console.panel import TimingNode, TrainingPanelSession, TrainingPanelStats, render_training_panel
from motrix_rl.log.timing import TimingReport
from motrix_rl.log.training_metrics import TrainingMetrics
from motrix_rl.worker import WorkerContext

pytestmark = pytest.mark.integration


class _ToyCollectorWorker(CollectorWorker):
    """Register the simulator-free fixture only inside its spawned test worker."""

    def run(self, context: WorkerContext) -> None:
        register_toy()
        super().run(context)


def _capture_training_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[TrainingPanelSession, list[TrainingPanelStats], Mock]:
    session = TrainingPanelSession(interval_seconds=0.0)
    frames: list[TrainingPanelStats] = []
    monkeypatch.setattr(session, "_draw", frames.append)
    open_session = Mock(return_value=session)
    monkeypatch.setattr(TrainingPanelSession, "open", open_session)
    return session, frames, open_session


def _assert_timing_node_bounds(node: TimingNode) -> None:
    assert node.duration_ms is not None and node.duration_ms >= 0.0
    for child in node.children:
        assert child.duration_ms is not None and 0.0 <= child.duration_ms <= node.duration_ms
        _assert_timing_node_bounds(child)
    assert sum(child.duration_ms for child in node.children) <= node.duration_ms * (1.0 + 1e-6)


@pytest.mark.parametrize("resume", [False, True])
def test_trainer_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool) -> None:
    resume_from = None
    initial_iteration = 0
    initial_env_steps = 0
    if resume:
        with monkeypatch.context() as warmup_patch:
            _capture_training_panel(warmup_patch)
            snapshot = _run_trainer(tmp_path, warmup_patch, pi_ema=0.995, iterations=5)
        initial_iteration = snapshot["iteration"]
        initial_env_steps = snapshot["sim_steps"]
        policy = checkpoints.best_policy(runs.read_metadata(tmp_path), tmp_path)
        ema = torch.load(policy, map_location="cpu", weights_only=False)
        torch.testing.assert_close(ema["pi"], snapshot["pi_avg"])
        resume_from = str(checkpoints.resolve_resume_checkpoint_path(tmp_path))

    from motrix_rl_supermimic.learner import Learner
    from motrix_rl_supermimic.transitions import Transitions

    session, frames, open_session = _capture_training_panel(monkeypatch)
    observed: list[tuple[torch.Tensor, torch.Tensor]] = []
    ingest_step = Learner.ingest_step

    def capture_ingest_step(
        learner: Learner,
        transitions: Transitions,
        *,
        env_ids: tuple[int, ...] | None = None,
        on_copied: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        # Ring views are borrowed; retain raw inputs before ingest or slot reuse.
        assert env_ids is None
        observed.append((transitions.reward.cpu().clone()[None], transitions.done.cpu().clone()[None]))
        return ingest_step(learner, transitions, env_ids=env_ids, on_copied=on_copied)

    reports: list[TimingReport] = []
    record_timings = TrainingMetrics.record_timings

    def capture_timings(metrics: TrainingMetrics, report: TimingReport) -> None:
        reports.append(report)
        record_timings(metrics, report)

    monkeypatch.setattr(TrainingMetrics, "record_timings", capture_timings)
    monkeypatch.setattr(Learner, "ingest_step", capture_ingest_step)
    snapshot = _run_trainer(tmp_path, monkeypatch, pi_ema=0.995, resume_from=resume_from)

    open_session.assert_called_once_with(title="supermimic-toy-training/motrix.supermimic", screen=True)
    assert frames
    final = frames[-1]
    assert final.iteration == final.total_iterations == snapshot["iteration"]
    assert final.initial_iteration == initial_iteration
    assert session._closed
    assert session._active.env_steps == snapshot["sim_steps"] > initial_env_steps
    assert final.checkpoint_path == str(tmp_path / "ckpt" / "last.pt")
    roots = {root.name: root for root in final.timings}
    assert set(roots) == {"collector", "learner"}
    assert {child.name for child in roots["collector"].children} == {
        "weight_load",
        "policy_inference",
        "env_step",
        "input_history",
        "publish",
    }
    assert {child.name for child in roots["learner"].children} == {"wait", "ingest", "update"}
    for root in roots.values():
        _assert_timing_node_bounds(root)
    console = Console(width=180, force_terminal=False, color_system=None)
    with console.capture() as captured:
        console.print(render_training_panel(final, view="timing"))
    rendered = captured.get()
    for stage in (
        "collector",
        "weight_load",
        "policy_inference",
        "env_step",
        "publish",
        "learner",
        "wait",
        "ingest",
        "update",
        "optimize",
        "weight_publish",
    ):
        assert stage in rendered

    learner_cycles = [root for report in reports for root in report.roots if root.name == "learner"]
    assert len(learner_cycles) <= len(observed) <= 2 * len(learner_cycles)
    update_calls = 0
    warmup_cycles = []
    for root in learner_cycles:
        assert root.calls == 1
        stages = {stage.name: stage for stage in root.children}
        assert {"wait", "ingest"} <= stages.keys()
        assert stages["ingest"].calls == 1
        assert root.total_s > 0.0
        assert all(0.0 <= stage.total_s <= root.total_s for stage in stages.values())
        assert sum(stage.total_s for stage in stages.values()) <= root.total_s * (1.0 + 1e-6)
        if "update" not in stages:
            warmup_cycles.append(root)
            continue
        update = stages["update"]
        assert update.calls > 0
        children = {child.name: child for child in update.children}
        assert children["optimize"].calls == update.calls
        if "weight_publish" in children:
            assert 0 < children["weight_publish"].calls <= update.calls
        assert sum(child.total_s for child in update.children) <= update.total_s * (1.0 + 1e-6)
        update_calls += update.calls
    assert update_calls == final.iteration - initial_iteration
    if not resume:
        assert warmup_cycles, "warmup ingests must not fabricate learner updates"
    loss_keys = ("train/wm_loss", "train/policy_loss", "train/value_loss")
    assert set(loss_keys) <= final.metrics.keys()
    assert all(math.isfinite(final.metrics[key]) for key in loss_keys)
    with console.capture() as overview_capture:
        console.print(render_training_panel(final, view="overview"))
    overview = overview_capture.get()
    for group in ("train", "collector", "reward", "imagination", "run"):
        assert f"{group} (" in overview
    assert all(initial_iteration <= frame.iteration <= final.iteration for frame in frames)
    assert all(frame.show_episode_summary for frame in frames)
    # A plain per-environment sum is an independent reference for raw returns;
    # do not use the learner's normalized sim_reward or duplicate tracker logic.
    rewards = torch.cat([reward for reward, _ in observed]).tolist()
    dones = torch.cat([done for _, done in observed]).tolist()
    episodes: list[tuple[int, int, float, int]] = []
    for env in range(len(rewards[0])):
        boundaries = [-1] + [step for step, done in enumerate(dones) if done[env]]
        for start, end in zip(boundaries, boundaries[1:]):
            raw_return = sum(rewards[step][env] for step in range(start + 1, end + 1))
            episodes.append((end, env, raw_return, end - start))
    recent = sorted(episodes)[-100:]
    assert recent
    assert max(length for _, _, _, length in recent) <= ToyEnvCfg(max_episode_seconds=0.08).max_episode_steps
    assert final.mean_return == pytest.approx(sum(ret for _, _, ret, _ in recent) / len(recent))
    assert final.mean_episode_length == pytest.approx(sum(length for _, _, _, length in recent) / len(recent))
    assert math.isfinite(final.mean_return)
    assert math.isfinite(final.mean_episode_length)
    assert final.mean_return != pytest.approx(final.metrics["reward/sim_reward"])
    assert final.metrics["episode/recent_return_mean"] == final.mean_return
    assert final.metrics["episode/recent_length_mean"] == final.mean_episode_length


def test_training_log_cadence_keeps_latest_losses_independent_of_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import Mapping

    import motrix_rl_supermimic.optim as optim_module
    import motrix_rl_supermimic.trainer as trainer_module
    from motrix_rl_supermimic.learner import Learner

    from motrix_rl.log.training_logger import TrainingLogger

    session, _, _ = _capture_training_panel(monkeypatch)
    # Suppress wall-clock observations so only iteration boundaries request losses.
    session.interval_seconds = float("inf")
    emissions: list[tuple[int, dict[str, float]]] = []

    def capture_emit(logger: TrainingLogger, values: Mapping[str, float]) -> None:
        emissions.append((logger.iteration, dict(values)))

    monkeypatch.setattr(TrainingLogger, "_emit", capture_emit)
    make_logger = Mock(wraps=TrainingLogger)
    monkeypatch.setattr(trainer_module, "TrainingLogger", make_logger)
    train_iteration = Learner.train_iteration

    def numbered_losses(learner: Learner) -> tuple[torch.Tensor, tuple[torch.Tensor | float, ...]]:
        _, row = train_iteration(learner)
        # Unique values make stale observations visible without predicting training losses.
        return torch.tensor(float(learner.iteration)), (
            float(learner.iteration + 100),
            float(learner.iteration + 200),
            *row[2:],
        )

    monkeypatch.setattr(Learner, "train_iteration", numbered_losses)
    decay = Mock(wraps=optim_module.trigger_decay)
    monkeypatch.setattr(optim_module, "trigger_decay", decay)
    _run_trainer(tmp_path, monkeypatch, pi_ema=0.995, iterations=12, logging_interval=3)

    make_logger.assert_called_once()
    assert make_logger.call_args.kwargs["interval"] == 3
    loss_emissions = [(iteration, values) for iteration, values in emissions if "train/wm_loss" in values]
    assert [iteration for iteration, _ in loss_emissions] == [3, 6, 9, 12]
    for iteration, values in loss_emissions:
        assert values["train/wm_loss"] == float(iteration)
        assert values["train/policy_loss"] == float(iteration + 100)
        assert values["train/value_loss"] == float(iteration + 200)
    assert [call.args[1] for call in decay.call_args_list] == [5, 10]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="overlap stream contract requires CUDA")
def test_overlap_wm_orders_ingest_and_checkpoint_after_queued_updates(tmp_path, monkeypatch):
    _run_trainer(tmp_path, monkeypatch, 0.0, cuda_overlap=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA IPC requires CUDA")
@pytest.mark.parametrize("learner_device", ["cuda:0", "cuda"])
def test_trainer_starts_cuda_ipc_transport_after_collector_metadata(tmp_path, monkeypatch, learner_device):
    _run_trainer(tmp_path, monkeypatch, 0.0, cuda_ipc=True, learner_device=learner_device)


def test_trainer_closes_panel_when_collector_start_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from motrix_rl_supermimic.collector import CollectorWorker
    from motrix_rl_supermimic.randomness import derive_seed

    session, _, _ = _capture_training_panel(monkeypatch)
    failure = RuntimeError("collector startup failed")
    start_mock = Mock(side_effect=failure)
    monkeypatch.setattr(CollectorWorker, "start", start_mock)

    with pytest.raises(RuntimeError) as caught:
        _run_trainer(tmp_path, monkeypatch, pi_ema=0.995)

    assert caught.value is failure
    assert session._closed
    runtime = start_mock.call_args.kwargs["runtime"]
    assert runtime.seed == derive_seed(0, "environment", worker_id=0)
    assert runtime.log_path == tmp_path / "logs" / "collector.log"


def test_trainer_preserves_spawned_collector_failure_detail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from motrix_rl.worker import WorkerError, WorkerHandle

    session, _, _ = _capture_training_panel(monkeypatch)
    start = CollectorWorker.start

    def start_missing_task(worker: CollectorWorker, *args: Any, **kwargs: Any) -> WorkerHandle:
        return start(
            replace(worker, env_spec=replace(worker.env_spec, sim="supermimic-missing-collector-task")),
            *args,
            **kwargs,
        )

    monkeypatch.setattr(_ToyCollectorWorker, "start", start_missing_task)

    with pytest.raises(WorkerError, match="supermimic-missing-collector-task"):
        _run_trainer(tmp_path, monkeypatch, pi_ema=0.995)

    assert session._closed
    collector_log = (tmp_path / "logs" / "collector.log").read_text()
    assert "ValueError" in collector_log
    assert "supermimic-missing-collector-task" in collector_log


def test_trainer_shows_learner_boot_and_closes_panel_when_initialization_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import motrix_rl_supermimic.trainer as trainer_module

    session, _, open_session = _capture_training_panel(monkeypatch)
    boot_panel = Mock(wraps=session.boot_panel)
    monkeypatch.setattr(session, "boot_panel", boot_panel)
    failure = RuntimeError("learner initialization failed")

    def fail_initialization(*args: Any, **kwargs: Any) -> None:
        open_session.assert_called_once()
        boot_panel.assert_called_once()
        workers = boot_panel.call_args.args[0]
        assert {worker.name for worker in workers} == {"learner", "collector"}
        learner_row = next(worker for worker in workers if worker.name == "learner")
        assert learner_row.log_path == tmp_path / "logs" / "learner.log"
        assert not session._closed
        raise failure

    monkeypatch.setattr(trainer_module, "Learner", fail_initialization)

    with pytest.raises(RuntimeError) as caught:
        _run_trainer(tmp_path, monkeypatch, pi_ema=0.995)

    assert caught.value is failure
    assert session._closed


def _run_trainer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pi_ema: float,
    *,
    cuda_overlap: bool = False,
    cuda_ipc: bool = False,
    learner_device: str = "cuda:0",
    iterations: int = 20,
    resume_from: str | None = None,
    logging_interval: int = 5,
) -> dict[str, Any]:
    pytest.importorskip("motrix_rl")
    register_toy()
    env_name = "supermimic-toy-training"
    from motrix_rl_supermimic.provider import SuperMimicProvider

    from motrix_rl.contracts import TrainerContext
    from motrix_rl.log.live import MotrixLiveLogger

    cfg = SuperMimicCfg(
        device=learner_device if cuda_overlap or cuda_ipc else "cpu",
        agent=AgentCfg(hidden=32, z_dim=8, pi_ema=pi_ema, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            iterations=iterations,
            save_ema_policy=True,
            buffer_steps=64,
            utd=0.5,
            horizon=4,
            wm_window=2,
            wm_batches=1,
            wm_batch=64,
            pi_batch=64,
            warmup_steps=4,
            wm_only_iters=2,
            critic_epochs=1,
            critic_minibatches=2,
            lr=3e-3,
            log_every=5,
            ckpt_every=20,
            amp="none",
            compile_wm_norms=False,
            compile_actor_kernel=False,
            compile_wm_kernel=False,
            cuda_graph_wm_loss=False,
            cuda_graph_actor_loss=False,
            cuda_graph_critic_step=False,
            overlap_wm=False,
        ),
        collector=CollectorCfg(
            block_steps=2,
            queue_blocks=2,
            snapshot_every=5,
            worker_timeout=60.0,
            policy_device="cuda:0" if cuda_ipc else "cpu",
        ),
    )
    if cuda_overlap:
        cfg.trainer.iterations = 4
        cfg.trainer.wm_only_iters = 4
        cfg.trainer.wm_batch = 8
        cfg.trainer.overlap_wm = True
        cfg.trainer.utd = 1.0
        cfg.trainer.ckpt_every = 4
    runs.write_metadata(tmp_path, runs.make_metadata(env_name, "motrix", "torch", "supermimic", 0, "pt"))
    context = TrainerContext(
        run=runs.open_run_context(tmp_path),
        env_name=env_name,
        run_dir=Path(tmp_path),
        checkpoint_dir=Path(tmp_path) / "ckpt",
        sim=None,
        checkpoint_format="pt",
        num_envs=4,
        play_num_envs=1,
        seed=0,
        rl_cfg=cfg,
        logging=LoggingConfig(backend="tensorboard", interval=logging_interval),
        checkpoint=None,
        metrics=MotrixLiveLogger.disabled(),
        resume_from=resume_from,
    )
    import motrix_rl_supermimic.trainer as trainer_module

    monkeypatch.setattr(trainer_module, "CollectorWorker", _ToyCollectorWorker)
    specs = []
    channel_type = trainer_module.WeightChannelShared

    def channel(spec):
        specs.append(spec)
        return channel_type(spec)

    monkeypatch.setattr(trainer_module, "WeightChannelShared", channel)
    senders = []
    sender_type = trainer_module.GpuIpcWeightSender if cuda_ipc else trainer_module.HostWeightSender

    def sender(*args):
        endpoint = sender_type(*args)
        senders.append(endpoint)
        return endpoint

    monkeypatch.setattr(trainer_module, "GpuIpcWeightSender" if cuda_ipc else "HostWeightSender", sender)
    epochs = {"queued": 0, "waited": 0, "ingest": 0, "save": 0}
    if cuda_overlap:
        # Scope the proxy to the trainer's imports: torch CUDA internals and
        # Learner receive real streams, including the side-stream context.
        class StreamWait:
            def __init__(self, stream):
                self.stream = stream

            def wait_stream(self, other):
                self.stream.wait_stream(other)
                epochs["waited"] = epochs["queued"]

            def record_event(self, event=None):
                return self.stream.record_event(event)

            def __cuda_stream__(self):
                return self.stream.__cuda_stream__()

            @property
            def cuda_stream(self):
                return self.stream.cuda_stream

            @property
            def device(self):
                return self.stream.device

        class CudaProxy:
            def __getattr__(self, name):
                return getattr(torch.cuda, name)

            def current_stream(self, device=None):
                return StreamWait(torch.cuda.current_stream(device))

        class TorchProxy:
            cuda = CudaProxy()

            def __getattr__(self, name):
                return getattr(torch, name)

        monkeypatch.setattr(trainer_module, "torch", TorchProxy())
        learner_type = trainer_module.Learner
        wm_update = learner_type.wm_update
        save = learner_type.save
        ingest_step = learner_type.ingest_step
        import motrix_rl_supermimic.learner as learner_module

        monkeypatch.setattr(learner_module, "torch", TorchProxy())

        def queued_update(learner):
            assert torch.cuda.current_stream(learner.dev) == learner.wm_side
            loss = wm_update(learner)
            epochs["queued"] += 1
            return loss

        def guarded_ingest_step(learner, transitions, *, env_ids=None, on_copied=None):
            result = ingest_step(learner, transitions, env_ids=env_ids, on_copied=on_copied)
            assert epochs["waited"] == epochs["queued"], "ingest must wait for pending WM updates"
            epochs["ingest"] += 1
            return result

        def guarded_save(learner, wall_time):
            result = save(learner, wall_time)
            # save itself flushes the side stream before serializing state.
            assert epochs["waited"] == epochs["queued"], "checkpoint can read pending WM state"
            epochs["save"] += 1
            return result

        monkeypatch.setattr(learner_type, "wm_update", queued_update)
        monkeypatch.setattr(learner_type, "save", guarded_save)
        monkeypatch.setattr(learner_type, "ingest_step", guarded_ingest_step)
    initial_iteration = (
        torch.load(resume_from, map_location="cpu", weights_only=False)["iteration"] if resume_from else 0
    )
    trainer = SuperMimicProvider().create_trainer(context)
    trainer.train()
    assert runs.read_metadata(tmp_path).sim_device == "cpu"
    assert len(senders) == 1
    assert senders[0].params[0].is_cuda == cuda_ipc
    assert senders[0].version == (
        1 + cfg.trainer.iterations // cfg.collector.snapshot_every - initial_iteration // cfg.collector.snapshot_every
    )
    assert tuple(section.name for section in specs[0].modules) == ("policy",)

    ckpt = Path(tmp_path) / "ckpt"
    assert (ckpt / "last.pt").exists()
    snapshot = torch.load(ckpt / "last.pt", map_location="cpu", weights_only=False)
    assert snapshot["iteration"] == cfg.trainer.iterations
    if cuda_overlap:
        assert epochs["queued"] == cfg.trainer.iterations
        assert epochs["ingest"] > 1
        assert epochs["save"] == 1
    return snapshot


class _RandomReference(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("offset", torch.rand(1), persistent=False)

    def forward(self, goal: torch.Tensor) -> torch.Tensor:
        return self.offset.expand(goal.shape[0], 1)


@pytest.mark.parametrize("checkpoint_goal_frames", [2, 3])
def test_play_loads_policy_and_preserves_step_failure(tmp_path, monkeypatch, checkpoint_goal_frames):
    pytest.importorskip("motrix_rl")
    register_toy()
    from motrix_rl_supermimic.trainer import SuperMimicTrainer

    from motrix_rl.contracts import TrainerContext
    from motrix_rl.log.live import MotrixLiveLogger

    cfg = SuperMimicCfg(
        device="cpu",
        agent=AgentCfg(hidden=16, pi_ref_skip=True, wm_hidden=0, wm_mirror=0.0),
        trainer=TrainerCfg(
            amp="none",
            compile_wm_norms=False,
            compile_actor_kernel=False,
            compile_wm_kernel=False,
            cuda_graph_wm_loss=False,
            cuda_graph_actor_loss=False,
            cuda_graph_critic_step=False,
            overlap_wm=False,
        ),
    )
    monkeypatch.setattr(ToyEnvCfg, "reference_action", lambda self: _RandomReference())
    play_env = make_toy(num_envs=1, cfg=ToyEnvCfg(goal_frames=2))
    play_env.reset()
    cfg.trainer.iterations = 1
    from motrix_rl_supermimic.learner import Learner

    task = ImaginedTask(play_env.cfg.for_imagined(), "cpu")
    learner = Learner(cfg, task, play_env.num_envs, play_env.cfg.ctrl_dt, "cpu", tmp_path, seed=17)
    with torch.no_grad():
        for parameter in learner.pi.parameters():
            parameter.zero_()
    learner.save(0.0)
    checkpoint_path = tmp_path / "last.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint["goal_frames"] = checkpoint_goal_frames
    torch.save(checkpoint, checkpoint_path)

    class _Stop(RuntimeError):
        pass

    play_env = make_toy(num_envs=1, cfg=ToyEnvCfg(goal_frames=2))
    play_env.reset()

    def stop_step(action):
        torch.testing.assert_close(action, learner.pi.reference_action.offset.expand_as(action))
        raise _Stop

    monkeypatch.setattr(play_env, "step", stop_step)

    from motrix_env_core.registry import EnvBuildSpec

    monkeypatch.setattr(EnvBuildSpec, "make", lambda self, **kwargs: play_env)
    context = TrainerContext(
        run=None,
        env_name="supermimic-toy",
        run_dir=tmp_path,
        checkpoint_dir=tmp_path,
        sim=None,
        checkpoint_format="pt",
        num_envs=1,
        play_num_envs=1,
        seed=0,
        rl_cfg=cfg,
        logging=LoggingConfig(backend="tensorboard", interval=5),
        checkpoint=None,
        metrics=MotrixLiveLogger.disabled(),
    )
    trainer = SuperMimicTrainer(context=context)
    if checkpoint_goal_frames != play_env.cfg.goal_frames:
        with pytest.raises(ValueError, match="goal_frames"):
            trainer.play(str(checkpoint_path))
    else:
        with pytest.raises(_Stop):
            trainer.play(str(checkpoint_path))


def test_resume_uses_checkpoint_root_before_nonpersistent_reference_factory(tmp_path, monkeypatch):
    from motrix_rl_supermimic.learner import Learner
    from motrix_rl_supermimic.trainer import SuperMimicTrainer

    from motrix_rl.contracts import TrainerContext
    from motrix_rl.log.live import MotrixLiveLogger

    register_toy()
    cfg = SuperMimicCfg(
        device="cpu",
        agent=AgentCfg(hidden=8, pi_ref_skip=True, wm_hidden=0, wm_mirror=0.0),
        trainer=TrainerCfg(
            amp="none",
            compile_wm_norms=False,
            compile_actor_kernel=False,
            compile_wm_kernel=False,
            cuda_graph_wm_loss=False,
            cuda_graph_actor_loss=False,
            cuda_graph_critic_step=False,
            overlap_wm=False,
        ),
    )
    monkeypatch.setattr(ToyEnvCfg, "reference_action", lambda self: _RandomReference())
    task = ImaginedTask(ToyEnvCfg().for_imagined(), "cpu")
    original = Learner(cfg, task, 1, 0.02, "cpu", tmp_path, seed=17)
    original.save(0)
    checkpoint_path = str(tmp_path / "last.pt")
    context = TrainerContext(
        run=None,
        env_name="supermimic-toy",
        run_dir=tmp_path,
        checkpoint_dir=tmp_path,
        sim=None,
        checkpoint_format="pt",
        num_envs=1,
        play_num_envs=1,
        seed=99,
        rl_cfg=cfg,
        logging=LoggingConfig(backend="tensorboard", interval=5),
        checkpoint=None,
        metrics=MotrixLiveLogger.disabled(),
        resume_from=checkpoint_path,
    )
    import motrix_rl_supermimic.trainer as trainer_module

    monkeypatch.setattr(trainer_module, "ImaginedTask", lambda cfg, device: task)
    loads = []
    load = torch.load

    def read_checkpoint(*args, **kwargs):
        loads.append(args[0])
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", read_checkpoint)
    load_checkpoint = Learner.load_checkpoint

    class _Restored(RuntimeError):
        pass

    def restored(learner, checkpoint):
        # This value is absent from state_dict and cannot be repaired by load.
        torch.testing.assert_close(learner.pi.reference_action.offset, original.pi.reference_action.offset)
        assert learner.root_seed == original.root_seed
        load_checkpoint(learner, checkpoint)
        raise _Restored

    monkeypatch.setattr(Learner, "load_checkpoint", restored)
    with pytest.raises(_Restored):
        SuperMimicTrainer(context=context).train()
    assert loads == [checkpoint_path]
