# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import multiprocessing as mp
import random
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from motrix_rl_appo.config import AppoCfg, NetworkCfg
from motrix_rl_appo.learner import APPOLearner
from motrix_rl_appo.trainer import (
    AppoTrainer,
    check_worker,
    resolve_execution_config,
    restore_rng,
    rng_state,
    stop_worker,
    wait_ready,
)

from motrix_rl import checkpoints, runs
from motrix_rl.config import CheckpointConfig, LoggingConfig
from motrix_rl.contracts import TrainerContext
from motrix_rl.cpu_scheduling import CpuSchedulingCfg
from motrix_rl.worker import WorkerRuntime


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_unsupported_cuda_graph_resolves_without_mutating_request(device: str, caplog) -> None:
    cfg = AppoCfg()
    cfg.algorithm = replace(cfg.algorithm, execution="cuda_graph", fused_optimizer=True)
    resolved = resolve_execution_config(cfg, torch.device(device))
    assert resolved.algorithm.execution == "compile"
    assert resolved.algorithm.fused_optimizer
    assert cfg.algorithm.execution == "cuda_graph"
    assert "cuda_graph -> compile" in caplog.text
    assert device in caplog.text


@pytest.mark.parametrize(
    "device,mode", [("cuda", "cuda_graph"), ("cuda", "compile"), ("mps", "eager"), ("cpu", "compile")]
)
def test_supported_execution_request_is_preserved(device: str, mode: str, caplog) -> None:
    cfg = AppoCfg()
    cfg.algorithm = replace(cfg.algorithm, execution=mode, fused_optimizer=True)
    assert resolve_execution_config(cfg, torch.device(device)) is cfg
    assert not caplog.records


class FakeProcess:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeWorker:
    def __init__(self, alive: bool = True) -> None:
        self.is_alive = alive
        self.exitcode = None if alive else 0
        self.process = FakeProcess()
        self.terminated = False
        self.killed = False

    def check(self) -> None:
        pass

    def close(self) -> None:
        self.process.close()

    def join(self, timeout: float) -> None:
        pass

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self.is_alive = False


def test_startup_timeout_and_clean_exit_are_reported() -> None:
    ctx = mp.get_context("spawn")
    startup, startup_tx = ctx.Pipe()
    try:
        waiting = []
        with pytest.raises(TimeoutError, match="startup metadata"):
            wait_ready(FakeWorker(), startup, timeout=0.001, on_wait=lambda: waiting.append(True))
        assert waiting  # startup polling offers a log refresh without weakening the timeout
        with pytest.raises(RuntimeError, match="unexpectedly"):
            check_worker(FakeWorker(alive=False))
    finally:
        for pipe in (startup, startup_tx):
            pipe.close()


def test_cleanup_escalates_to_kill_and_closes_process() -> None:
    worker = FakeWorker()
    stop_worker(worker)
    assert worker.terminated and worker.killed and worker.process.closed


def test_periodic_and_final_checkpoint_manifest_and_warm_state(tmp_path) -> None:
    cfg = AppoCfg(actor=NetworkCfg(hidden_dims=[4]), critic=NetworkCfg(hidden_dims=[4]))
    context = TrainerContext(
        None,
        "fake",
        tmp_path,
        tmp_path / "checkpoints",
        None,
        "pt",
        2,
        1,
        4,
        cfg,
        LoggingConfig("tensorboard", 1),
        CheckpointConfig(1),
    )
    trainer = AppoTrainer(context=context)
    learner = APPOLearner(cfg, 2, 3, 1, "cpu")
    learner.update_count = 7
    learner.global_step = 28
    periodic = context.checkpoint_dir / "checkpoint_7.pt"
    trainer._save(learner, 4, periodic)
    assert checkpoints.resume_checkpoint(tmp_path) == periodic
    saved = torch.load(periodic, weights_only=False)
    expected = (random.random(), np.random.rand(), torch.rand(3))
    restored = APPOLearner(cfg, 2, 3, 1, "cpu")
    restored.load_state_dict(saved["learner"])
    restore_rng(saved["rng"])
    actual = (random.random(), np.random.rand(), torch.rand(3))
    assert expected[:2] == actual[:2]
    torch.testing.assert_close(expected[2], actual[2])
    assert restored.update_count == 7 and restored.global_step == 28
    final = checkpoints.final_checkpoint_path("pt", tmp_path)
    trainer._save(restored, 4, final)
    assert checkpoints.resume_checkpoint(tmp_path) == final
    policy_artifact = checkpoints.read_manifest(tmp_path).artifacts[checkpoints.BEST_POLICY]
    assert context.checkpoint_dir / policy_artifact.path == final


@pytest.mark.integration
@pytest.mark.parametrize(
    "sim_device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_real_cartpole_spawn_resume_and_deterministic_play(tmp_path, monkeypatch, sim_device) -> None:
    """Exercise spawn, transport, checkpointing and playback on the selected simulator."""
    from motrix_rl_appo.networks import build_actor

    from motrix_env_core.renderer import RenderConfig
    from motrix_rl_appo import trainer as trainer_module

    forced_updates = []
    queue_depths = []
    record_metrics = trainer_module.TrainingMetrics.record
    from motrix_rl.transport.gpu_ipc_ring import GpuIpcTransitionRing
    from motrix_rl.transport.ring import HostTransitionRing

    ring_type = HostTransitionRing if sim_device == "cpu" else GpuIpcTransitionRing
    has_next = ring_type.has_next
    first_poll = [True]

    def initially_empty(ring):
        if first_poll[0]:
            first_poll[0] = False
            return False
        return has_next(ring)

    def capture_metrics(self, values):
        if "collector/queue_depth" in values:
            queue_depths.append(values["collector/queue_depth"])
        record_metrics(self, values)

    monkeypatch.setattr(ring_type, "has_next", initially_empty)
    monkeypatch.setattr(trainer_module.TrainingMetrics, "record", capture_metrics)
    refresh = trainer_module.TrainingMetrics.flush

    def capture_refresh(self, *, force: bool = False) -> None:
        if force:
            forced_updates.append((self.iteration, self.env_steps))
        refresh(self, force=force)

    monkeypatch.setattr(trainer_module.TrainingMetrics, "flush", capture_refresh)
    from motrix_rl.console.metric_panel import MetricsPanel

    original_update = trainer_module.APPOLearner.update
    original_metrics_panel = trainer_module.TrainingPanelSession.metrics_panel
    active_sessions = []

    def capture_metrics_panel(self, **kwargs):
        phase = original_metrics_panel(self, **kwargs)
        active_sessions.append(self)
        return phase

    def require_metrics_stage(self, batch):
        assert active_sessions and isinstance(active_sessions[-1]._active, MetricsPanel)
        return original_update(self, batch)

    monkeypatch.setattr(trainer_module.TrainingPanelSession, "metrics_panel", capture_metrics_panel)
    monkeypatch.setattr(trainer_module.APPOLearner, "update", require_metrics_stage)
    cfg = AppoCfg(
        actor=NetworkCfg(hidden_dims=[8]),
        critic=NetworkCfg(hidden_dims=[8]),
        rollout_steps=2,
        max_iterations=2,
        # A single slot exercises publication-before-sideband ordering under
        # backpressure: the learner must release its chunk before waiting.
        queue_chunks=1,
        device="cpu" if sim_device == "cpu" else None,
        collector_device="cpu" if sim_device == "cpu" else None,
        worker_timeout=30,
    )
    cfg.algorithm.num_learning_epochs = 1
    cfg.algorithm.num_mini_batches = 1
    sim = None
    if torch.device(sim_device).type == "cuda":
        pytest.importorskip("motrix_env_motrixsim_warp.register")
        sim = "motrixsim-warp"
    runs.write_metadata(tmp_path, runs.make_metadata("cartpole", "motrix", "torch", "appo", 4, "pt", sim=sim))
    context = TrainerContext(
        runs.open_run_context(tmp_path),
        "cartpole",
        tmp_path,
        tmp_path / "checkpoints",
        sim,
        "pt",
        2,
        1,
        4,
        cfg,
        LoggingConfig("tensorboard", 1),
        CheckpointConfig(1),
        sim_device=sim_device,
    )
    AppoTrainer(context=context).train()
    assert runs.read_metadata(tmp_path).sim_device == sim_device
    assert queue_depths[0] == 0.0
    assert any(depth == 1 for depth in queue_depths)
    final = checkpoints.resume_checkpoint(tmp_path)
    saved = torch.load(final, weights_only=False)
    assert saved["iteration"] == 2 and saved["learner"]["global_step"] == 8
    assert (context.checkpoint_dir / "checkpoint_1.pt").is_file()
    cfg.max_iterations = 3
    AppoTrainer(context=replace(context, resume_from=str(final))).train()
    saved = torch.load(final, weights_only=False)
    assert saved["iteration"] == 3 and saved["learner"]["global_step"] == 12
    assert forced_updates == [(2, 8), (3, 12)]
    # An already-complete resume still creates a training stage and saves the
    # final artifact without fabricating another learner update.
    AppoTrainer(context=replace(context, resume_from=str(final))).train()
    assert torch.load(final, weights_only=False)["iteration"] == 3
    assert len(active_sessions) == 3

    class OneStepRenderer:
        def __init__(self) -> None:
            self.closed = False
            self.calls = 0

        @property
        def is_closed(self) -> bool:
            return self.calls > 0

        def render(self) -> None:
            self.calls += 1

        def close(self) -> None:
            self.closed = True

    renderer = OneStepRenderer()
    monkeypatch.setattr(trainer_module, "create_renderer", lambda env, config: renderer)
    original_build = build_actor
    observed: list[torch.Tensor] = []

    def playback_actor(network_cfg, obs_dim: int, action_dim: int):
        actor = original_build(network_cfg, obs_dim, action_dim)
        mean = actor.mean

        def tracked_mean(obs: torch.Tensor) -> torch.Tensor:
            assert obs.device == torch.device(sim_device)
            result = mean(obs)
            observed.append(result.detach().clone())
            torch.testing.assert_close(result, mean(obs))
            return result

        def reject_sample(obs: torch.Tensor):
            raise AssertionError("play must use deterministic mean, not sample")

        actor.mean = tracked_mean
        actor.sample = reject_sample
        return actor

    monkeypatch.setattr(trainer_module, "build_actor", playback_actor)
    AppoTrainer(context=replace(context, render=RenderConfig(headless=True))).play(str(final))
    assert len(observed) == 1 and renderer.calls == 1 and renderer.closed


@pytest.mark.integration
def test_real_go2_timeout_hook_and_collector_bootstrap() -> None:
    """Exercise the real ArrayEnv capture hook, not just its helper in isolation."""
    from motrix_rl_appo.collector import ChunkCollector
    from motrix_rl_appo.networks import build_actor, build_critic

    from motrix_env_core import registry

    build = registry.resolve("go2-walk-flat")
    build.env_cfg.max_episode_seconds = build.env_cfg.ctrl_dt
    env = build.make(num_envs=2, headless=True)
    cfg = AppoCfg(
        actor=NetworkCfg(hidden_dims=[8]),
        critic=NetworkCfg(hidden_dims=[8]),
        rollout_steps=1,
        device="cpu",
        collector_device="cpu",
    )
    env.initialize()
    actor = build_actor(cfg.actor, env.observation_spec.policy.space.shape[0], env.action_space.shape[0])
    critic = build_critic(cfg.critic, env.observation_spec.value_or_policy.space.shape[0])
    # A constant nonzero bootstrap makes reward folding observable independently
    # of random initialization or noisy observation values.
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        critic.mlp[-1].bias.fill_(2.0)
    collector = ChunkCollector(env, actor, critic, cfg, torch.device("cpu"))
    chunk, returns, lengths, _, _ = collector.collect()
    state = env.state
    final = state.final_obs
    assert final is not None
    assert state.truncated.all() and not state.terminated.any()
    assert final.env_ids.tolist() == [0, 1]
    assert final.obs.policy.shape == (2, env.observation_spec.policy.space.shape[0])
    assert final.obs.value.shape == (2, env.observation_spec.value_or_policy.space.shape[0])
    torch.testing.assert_close(chunk["rewards"][:, 0], state.reward + cfg.algorithm.gamma * 2.0)
    torch.testing.assert_close(torch.tensor(returns), state.reward)
    assert lengths == [1, 1]
    assert chunk["dones"].all()
    torch.testing.assert_close(chunk["last_critic_obs"], state.obs.value_or_policy)
    owned = final.obs.value.clone()
    env.step(torch.zeros((2, env.action_space.shape[0])))
    torch.testing.assert_close(final.obs.value, owned)


@pytest.mark.parametrize("cpu_scheduling", [None, CpuSchedulingCfg("topology")])
def test_cleanup_failure_still_closes_logging_and_panel(
    tmp_path, monkeypatch, cpu_scheduling: CpuSchedulingCfg | None
) -> None:
    import logging

    from motrix_rl_appo import trainer as trainer_module

    closed = []

    class Panel:
        def boot_panel(self, workers):
            return self

        def message(self, text):
            pass

        def refresh(self):
            pass

        def close(self):
            closed.append("panel")

    class Log:
        def __init__(self, run_dir, metrics, **kwargs):
            pass

        def close(self):
            closed.append("training_log")

    def fail_startup(*args, **kwargs):
        raise ValueError("startup failed")

    def fail_cleanup(worker):
        raise RuntimeError("worker cleanup failed")

    monkeypatch.setattr(trainer_module.TrainingPanelSession, "open", lambda **kwargs: Panel())
    monkeypatch.setattr(trainer_module, "TrainingLogger", Log)
    runtimes: list[WorkerRuntime] = []

    def capture_start(self, ctx, *, name: str, runtime: WorkerRuntime, placement=None) -> FakeWorker:
        runtimes.append(runtime)
        return FakeWorker()

    monkeypatch.setattr(trainer_module.CollectorWorker, "start", capture_start)
    monkeypatch.setattr(trainer_module, "wait_ready", fail_startup)
    monkeypatch.setattr(trainer_module, "stop_worker", fail_cleanup)
    env_spec = SimpleNamespace(sim_device="cpu")
    monkeypatch.setattr(TrainerContext, "resolve_env", lambda _context: env_spec)
    namespace = logging.getLogger("motrix_rl_appo")
    original = (namespace.handlers[:], namespace.level, namespace.propagate)
    cfg = AppoCfg(device="cpu", collector_device="cpu")
    context = TrainerContext(
        None,
        "fake",
        tmp_path,
        tmp_path / "checkpoints",
        None,
        "pt",
        2,
        1,
        4,
        cfg,
        LoggingConfig("tensorboard", 1),
        CheckpointConfig(1),
    )
    context = replace(context, cpu_scheduling=cpu_scheduling)
    with pytest.raises(RuntimeError, match="worker cleanup failed"):
        AppoTrainer(context=context).train()
    assert len(runtimes) == 1
    assert runtimes[0].cpu_scheduling is cpu_scheduling
    assert runtimes[0].seed == context.seed
    assert runtimes[0].log_path == tmp_path / "logs" / "collector.log"
    assert closed == ["training_log", "panel"]
    assert (namespace.handlers, namespace.level, namespace.propagate) == original
    text = (tmp_path / "logs" / "learner.log").read_text()
    assert "Traceback (most recent call last)" in text and "ValueError: startup failed" in text


def test_rng_roundtrip() -> None:
    state = rng_state()
    expected = (random.random(), np.random.rand(), torch.rand(2))
    restore_rng(state)
    assert random.random() == expected[0]
    assert np.random.rand() == expected[1]
    torch.testing.assert_close(torch.rand(2), expected[2])
