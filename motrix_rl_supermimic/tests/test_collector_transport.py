# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector snapshots preserve policy bundles and reset boundaries."""

import math
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from _helpers import make_toy
from _supermimic_toy import POSITION, VELOCITY, ToyEnvCfg, _flat_state
from _supermimic_toy import register as register_toy
from motrix_rl_supermimic.config import AgentCfg
from motrix_rl_supermimic.networks import NormStatsView, Policy, build_policy
from motrix_rl_supermimic.randomness import derive_seed
from motrix_rl_supermimic.replay import ReplayBuffer, transition_schema
from motrix_rl_supermimic.transitions import Transitions
from motrix_rl_supermimic.transport import CollectorWeights, EncoderPublication

from motrix_env_core import registry
from motrix_env_core.rl.env import ArrayEnvState
from motrix_env_core.rl.metrics import CollectedMetrics, EpisodeMetricBatch
from motrix_rl.cpu_scheduling import CpuPlacement, CpuSchedulingSession
from motrix_rl.transport.inference_bundle import InferenceBundleSpec, ModuleSection, NormalizerSection
from motrix_rl.transport.ring import HostTransitionRing
from motrix_rl.transport.weight_channel import (
    GpuIpcWeightReceiver,
    GpuIpcWeightSender,
    HostWeightReceiver,
    HostWeightSender,
    WeightChannelShared,
)
from motrix_rl.worker import WorkerContext
from motrix_rl_supermimic import collector


@dataclass
class _TimingQueue:
    reports: list[collector.CollectorReport] = dataclass_field(default_factory=list)
    join_cancelled: bool = False
    closed: bool = False

    def close(self) -> None:
        self.closed = True

    def put(self, report: collector.CollectorReport) -> None:
        self.reports.append(report)

    def cancel_join_thread(self) -> None:
        self.join_cancelled = True


def _assert_collector_timings(timings: _TimingQueue, successful_pushes: int) -> None:
    assert timings.join_cancelled and timings.closed
    assert len(timings.reports) == successful_pushes
    for report in timings.reports:
        assert len(report.timings.roots) == 1
        root = report.timings.roots[0]
        assert root.name == "collector"
        assert root.calls == 1
        stages = {child.name: child for child in root.children}
        assert {"policy_inference", "env_step", "input_history", "publish"} <= stages.keys()
        assert stages.keys() <= {"weight_load", "policy_inference", "env_step", "input_history", "publish"}
        assert root.total_s > 0.0
        assert all(0.0 <= stage.total_s <= root.total_s for stage in stages.values())
        assert sum(stage.total_s for stage in stages.values()) <= root.total_s * (1.0 + 1e-6)
        assert all(stage.calls >= 0 for stage in stages.values())
        assert all(stages[name].calls == 1 for name in ("policy_inference", "env_step", "publish"))
        for child in stages["env_step"].children:
            assert 0.0 <= child.total_s <= stages["env_step"].total_s


@pytest.mark.parametrize(
    ("policy_device", "weight_ipc", "clamp"),
    [
        ("cpu", False, False),
        ("cpu", False, True),
        pytest.param(
            "cuda:0",
            False,
            False,
            marks=[pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")],
        ),
        pytest.param(
            "cuda:0",
            True,
            False,
            marks=[pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")],
        ),
    ],
)
@pytest.mark.parametrize("flatten_history", [True, False])
@pytest.mark.parametrize("complete_before_gauge_sample", [False, True])
def test_policy_bundle_and_transition_snapshots(
    monkeypatch, policy_device, weight_ipc, clamp, flatten_history, complete_before_gauge_sample
):
    register_toy()
    cfg = ToyEnvCfg(goal_frames=2)
    bias = 20.05 if clamp else 0.25
    if clamp:
        cfg.terminations.pop("limit")  # Keep episode reporting independent of the larger test actions.
    cfg.observations["policy"].flatten_history_dim = flatten_history
    model_env = make_toy(num_envs=2, cfg=cfg)
    model_env.reset()
    policy_input_spec = model_env.observation_spec.policy
    manager = make_toy(num_envs=2, cfg=cfg.for_collection())
    env = manager
    env.reset()
    agent = AgentCfg(hidden=16, z_dim=8, pi_ref_skip=False)
    schema = transition_schema(
        state_dim=env.world_state.size, context_dim=env.world_context.size, action_dim=env.action_space.shape[0]
    )
    goal_dim = env.observation_spec["goal"].space.shape[0]
    obs_dim = env.observation_spec.policy.frame_space.shape[0]
    action_dim = env.action_space.shape[0]
    live = build_policy(
        agent,
        obs_dim=obs_dim,
        goal_dim=goal_dim,
        action_dim=action_dim,
        device="cpu",
        observation_spec=policy_input_spec,
    )
    with torch.no_grad():
        for parameter in live.parameters():
            parameter.zero_()
        live.dec[-1].bias.fill_(bias)
        for norm in (live.obs_norm, live.goal_norm):
            norm.mean.fill_(2.0)
            norm.var.fill_(3.0)
            norm.count.fill_(11.0)
    modules = {"policy": live}
    normalizers = {}
    sections = []
    for name, policy in modules.items():
        for field, dim in (("obs_norm", obs_dim), ("goal_norm", goal_dim)):
            key = field
            normalizers[key] = NormStatsView(getattr(policy, field))
            sections.append(NormalizerSection(key, dim))
    shared = WeightChannelShared(
        InferenceBundleSpec(
            modules=tuple(
                ModuleSection(name, sum(p.numel() for p in policy.parameters())) for name, policy in modules.items()
            ),
            normalizers=tuple(sections),
        )
    )
    live.to(policy_device)
    sender = GpuIpcWeightSender(shared, torch.device(policy_device)) if weight_ipc else HostWeightSender(shared)
    sender.publish(modules, normalizers)
    stop = Event()
    sampling_active = False
    sampling_entries = []

    @contextmanager
    def pin(placement: CpuPlacement) -> Iterator[None]:
        nonlocal sampling_active
        sampling_entries.append(len(actions))
        sampling_active = True
        try:
            yield
        finally:
            sampling_active = False

    monkeypatch.setattr("motrix_rl.cpu_scheduling.pinned_primary", pin)
    actions = []
    snapshots = []
    original_snapshot = env.snapshot_transition

    def snapshot_transition(result):
        snapshots.append(result)
        return original_snapshot(result)

    monkeypatch.setattr(env, "snapshot_transition", snapshot_transition)
    full_resets = []
    original_reset = manager.reset

    def reset() -> ArrayEnvState:
        full_resets.append(True)
        # Extra environment/default-stream draws cannot perturb exploration.
        torch.rand(37)
        result = original_reset()
        manager._runtime._metrics_manager.metrics["norm_return"] = torch.tensor(0.75)
        manager._runtime._metrics_manager.metrics["not_ready"] = torch.tensor(float("nan"))
        manager._runtime._metrics_manager.metrics["per_lane"] = torch.tensor([1.0, 3.0])
        manager._runtime._metrics_manager.metrics["per_component"] = torch.tensor([[1, 3], [5, 7]])
        manager._runtime._metrics_manager.metrics["triggered"] = torch.tensor([True, False])
        manager._runtime._metrics_manager.metrics["train/diagnostic"] = torch.tensor(2.5)
        expected_states.append(
            _flat_state(
                env._runtime.read_view(POSITION),
                env._runtime.read_view(VELOCITY),
            )
        )
        return result

    monkeypatch.setattr(manager, "reset", reset)
    transported = []
    push_attempts = []
    original_step = manager.step
    expected_states = []

    def forbidden_build(*args, **kwargs):
        pytest.fail("Collector must not construct an imagined TaskMDP")

    from motrix_rl_supermimic.imagined_task import ImaginedTask

    monkeypatch.setattr(ImaginedTask, "__init__", forbidden_build)

    loaded = []
    receiver_for = collector.weight_receiver_for

    def capture_receiver(shared, params):
        receiver = receiver_for(shared, params)
        assert isinstance(receiver, GpuIpcWeightReceiver if weight_ipc else HostWeightReceiver)
        maybe_load = receiver.maybe_load

        def load(modules, normalizers, flat_params):
            result = maybe_load(modules, normalizers, flat_params)
            loaded.append(modules)
            return result

        monkeypatch.setattr(receiver, "maybe_load", load)
        return receiver

    monkeypatch.setattr(collector, "weight_receiver_for", capture_receiver)

    clock = 0.0
    original_monotonic = collector.time.monotonic

    def monotonic() -> float:
        return original_monotonic() + clock

    monkeypatch.setattr(collector, "time", SimpleNamespace(monotonic=monotonic, sleep=lambda _: None))

    def step(action: torch.Tensor) -> ArrayEnvState:
        nonlocal clock
        assert sampling_active == (bool(actions) and not stop.is_set())
        actions.append(action.clone())
        result = original_step(action)
        result.metrics.update(manager._runtime._metrics_manager.metrics)
        result = result.replace(
            episode_metrics={
                "pending": EpisodeMetricBatch(torch.tensor([float(len(actions)), 0.0]), torch.tensor([1, 0]))
            }
        )
        if complete_before_gauge_sample and len(actions) == 2:
            terminated = result.terminated.clone()
            terminated[0] = True
            result = result.replace(terminated=terminated)
        if len(actions) == 4:
            clock += 1.0
        result.reward_terms["diagnostic"] = torch.tensor([2 * len(actions) - 1, 2 * len(actions) + 1])
        return result

    parent_ring = HostTransitionRing(schema, 4, 2)
    connection = parent_ring
    handshake = []
    metadata = []

    class Startup:
        def send(self, message):
            assert message.schema.fields == schema.fields
            metadata.append(message)
            handshake.append("metadata")

        def recv(self):
            assert handshake == ["metadata"]
            handshake.append("connection")
            return connection

        def close(self):
            if handshake[-1] != "closed":
                handshake.append("closed")

    connect = collector.connect_producer

    def connect_producer(received):
        assert received is connection
        producer = connect(received)
        push = producer.push

        def capture(row):
            push_attempts.append(True)
            if len(push_attempts) == 1:
                return False  # A retry must not produce another transition timing report.
            transported.append({name: value.clone() for name, value in row.items()})
            result = push(row)
            if len(transported) == 4:
                stop.set()
            return result

        producer.push = capture
        return producer

    monkeypatch.setattr(collector, "connect_producer", connect_producer)
    monkeypatch.setattr(manager, "step", step)

    sentinel_torch_state: torch.Tensor
    sentinel_python_state: object
    sentinel_numpy_state: tuple

    def make(**kwargs):
        environment_seed = derive_seed(0, "environment", worker_id=0)
        assert kwargs["seed"] == environment_seed
        # WorkerRuntime(seed=...) owns global RNG initialization; collector.run() must not overwrite it.
        torch.testing.assert_close(torch.get_rng_state(), sentinel_torch_state)
        assert random.getstate() == sentinel_python_state
        actual_np = np.random.get_state()
        assert actual_np[0] == sentinel_numpy_state[0]
        np.testing.assert_array_equal(actual_np[1], sentinel_numpy_state[1])
        assert actual_np[2:] == sentinel_numpy_state[2:]
        return manager

    monkeypatch.setattr(registry.EnvBuildSpec, "make", lambda self, **kwargs: make(**kwargs))
    timings = _TimingQueue()
    saved_py = random.getstate()
    saved_np = np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        random.seed(98765)
        np.random.seed(98765)
        torch.manual_seed(98765)
        sentinel_python_state = random.getstate()
        sentinel_numpy_state = np.random.get_state()
        sentinel_torch_state = torch.get_rng_state().clone()
        try:
            collector.CollectorWorker(
                env_spec=registry.resolve("supermimic-toy"),
                num_envs=2,
                seed=0,
                action_noise=0.1,
                action_limit=20.0,
                block_steps=3,  # Stop partway through the second block; reports still own one step.
                agent=agent,
                policy_input_spec=policy_input_spec,
                policy_device=policy_device,
                weight_shared=shared,
                weight_params=sender.params,
                stop=stop,
                startup=Startup(),
                timings=timings,
            ).run(WorkerContext(CpuSchedulingSession(CpuPlacement(0, (), (0,)))))
        finally:
            random.setstate(saved_py)
            np.random.set_state(saved_np)
    assert timings.reports[0].env_metrics.episodes["pending"].total == 1.0
    assert timings.reports[3].env_metrics.episodes["pending"].total == (7.0 if complete_before_gauge_sample else 9.0)
    episode_samples = [
        report.env_metrics.episodes["pending"] for report in timings.reports if report.env_metrics.episodes
    ]
    assert sum(sample.total for sample in episode_samples) == 10.0
    assert sum(sample.count for sample in episode_samples) == 4
    assert sampling_entries == [1]
    assert not sampling_active
    assert handshake == ["metadata", "connection", "closed"]
    assert parent_ring.write_completed_count == 4
    _assert_collector_timings(timings, parent_ring.write_completed_count)
    for report in (timings.reports[0], timings.reports[3]):
        assert report.env_metrics.gauges["norm_return"] == 0.75
        assert report.env_metrics.gauges["per_lane"] == 2.0
        assert report.env_metrics.gauges["per_component"] == 4.0
        assert report.env_metrics.gauges["triggered"] == 0.5
        assert report.env_metrics.gauges["train/diagnostic"] == 2.5
        assert math.isnan(report.env_metrics.gauges["not_ready"])
    assert [report.reward_terms["diagnostic"] for report in timings.reports] == [2.0, 4.0, 6.0, 8.0]
    assert timings.reports[2].env_metrics == CollectedMetrics()
    assert all(report.valid_env_ids is None for report in timings.reports)
    if complete_before_gauge_sample:
        # The learner can stop after consuming this report, before the next
        # one-second gauge boundary, without losing the completed episode metric.
        report = timings.reports[1]
        assert report.env_metrics.gauges == {}
        assert report.env_metrics.episodes["pending"].total == 2.0
        assert report.env_metrics.episodes["pending"].count == 1
        assert len(report.completed_episodes.returns) == 1
        assert report.completed_episodes.lengths == (2,)
        assert timings.reports[3].env_metrics.episodes["pending"].count == 2
    else:
        assert timings.reports[1].env_metrics == CollectedMetrics()
        assert all(report.completed_episodes.returns == () for report in timings.reports)
        assert all(report.completed_episodes.lengths == () for report in timings.reports)
    assert full_resets == [True]
    assert len(actions) == 4
    assert len(push_attempts) == 5
    assert len(snapshots) == 4
    exploration = torch.Generator(device="cpu").manual_seed(derive_seed(0, "exploration", worker_id=0))
    replay = ReplayBuffer(
        4, 2, state_dim=env.world_state.size, context_dim=env.world_context.size, action_dim=action_dim
    )
    for action, row in zip(actions, transported, strict=True):
        expected = bias + 0.1 * torch.randn(action.shape, generator=exploration)
        torch.testing.assert_close(action, expected.clamp(-20, 20))
        replay.add(Transitions.from_dict(row))
    torch.testing.assert_close(replay.data["a"], torch.stack(actions))
    if clamp:
        assert (replay.data["a"] == 20).any() and (replay.data["a"] < 20).any()
    assert metadata[0].schema.fields == schema.fields
    assert metadata[0].env_observation_spec.policy.history_length == 1
    torch.testing.assert_close(transported[0]["s"], expected_states[0])
    torch.testing.assert_close(transported[0]["a"], actions[0])
    snapshot = transported[0]["s1"].clone()
    env.step(torch.zeros(2, action_dim))
    torch.testing.assert_close(transported[0]["s1"], snapshot)
    policy = loaded[-1]["policy"]
    expected = live
    for actual, wanted in zip(policy.parameters(), expected.parameters()):
        torch.testing.assert_close(actual, wanted)
    for field in ("obs_norm", "goal_norm"):
        actual, wanted = getattr(policy, field), getattr(expected, field)
        torch.testing.assert_close(actual.mean, wanted.mean)
        torch.testing.assert_close(actual.var, wanted.var)
        torch.testing.assert_close(actual.count, wanted.count)
    with torch.inference_mode():
        output = policy(
            torch.zeros(2, policy_input_spec.history_length, obs_dim, device=policy_device),
            torch.zeros(2, goal_dim, device=policy_device),
        )
    torch.testing.assert_close(output.cpu(), torch.full((2, action_dim), bias))


def test_collector_run_propagates_failure_and_closes_owned_resources(monkeypatch) -> None:
    register_toy()
    env = make_toy(num_envs=1)
    env.reset()
    policy_input_spec = env.observation_spec.policy
    shared = WeightChannelShared(InferenceBundleSpec(modules=(ModuleSection("policy", 0),)))
    timings = _TimingQueue()
    closed = []

    def fail_build(self, **kwargs):
        raise ValueError("test environment build failed")

    monkeypatch.setattr(registry.EnvBuildSpec, "make", fail_build)
    worker = collector.CollectorWorker(
        env_spec=registry.resolve("supermimic-toy"),
        num_envs=1,
        seed=0,
        action_noise=0.0,
        action_limit=20.0,
        block_steps=1,
        agent=AgentCfg(),
        policy_input_spec=policy_input_spec,
        policy_device="cpu",
        weight_shared=shared,
        weight_params=[],
        stop=Event(),
        startup=SimpleNamespace(close=lambda: closed.append(True)),
        timings=timings,
    )

    with pytest.raises(ValueError, match="test environment build failed"):
        worker.run(WorkerContext())

    assert closed == [True]
    _assert_collector_timings(timings, successful_pushes=0)


@pytest.mark.parametrize("failed_env_ids", [(1,), (0, 1)])
def test_collector_preserves_block_and_healthy_episode_on_numerical_failure(monkeypatch, failed_env_ids):
    """Failed endpoints stay finite in transit without becoming valid learning samples."""
    register_toy()
    cfg = ToyEnvCfg(goal_frames=2)
    model_env = make_toy(num_envs=2, cfg=cfg)
    model_env.reset()
    policy_input_spec = model_env.observation_spec.policy
    manager = make_toy(num_envs=2, cfg=cfg.for_collection())
    env = manager
    manager.reset()
    agent = AgentCfg(hidden=16, z_dim=8, pi_ref_skip=False)
    schema = transition_schema(
        state_dim=env.world_state.size, context_dim=env.world_context.size, action_dim=env.action_space.shape[0]
    )
    goal_dim = env.observation_spec["goal"].space.shape[0]
    obs_dim = env.observation_spec.policy.frame_space.shape[0]
    action_dim = env.action_space.shape[0]
    policy = build_policy(
        agent,
        obs_dim=obs_dim,
        goal_dim=goal_dim,
        action_dim=action_dim,
        device="cpu",
        observation_spec=policy_input_spec,
    )
    shared = WeightChannelShared(
        InferenceBundleSpec(
            modules=(ModuleSection("policy", sum(p.numel() for p in policy.parameters())),),
            normalizers=(
                NormalizerSection("obs_norm", obs_dim),
                NormalizerSection("goal_norm", goal_dim),
            ),
        )
    )
    sender = HostWeightSender(shared)
    sender.publish(
        {"policy": policy},
        {"obs_norm": NormStatsView(policy.obs_norm), "goal_norm": NormStatsView(policy.goal_norm)},
    )
    stop = Event()
    pushes, full_resets = [], []
    original_reset = manager.reset
    original_sim_step = manager.sim.step
    failed = []

    def sim_step(substeps, result=None):
        original_sim_step(substeps, result)
        if result is not None:
            if not failed:
                failed.append(True)
                result[list(failed_env_ids)] = 7  # only the first step fails numerically
            else:
                result.zero_()  # backend storage is overwritten every step

    original_snapshot = env.snapshot_transition
    snapshots = []
    engine_codes = []

    def snapshot_transition(result):
        row = original_snapshot(result)
        if not snapshots:
            row["s1"][list(failed_env_ids)] = float("nan")
        snapshots.append({name: value.clone() for name, value in row.items()})
        engine_codes.append(manager.engine_error_codes.clone())
        return row

    monkeypatch.setattr(env, "snapshot_transition", snapshot_transition)
    parent_ring = HostTransitionRing(schema, 4, 2)
    connection = parent_ring
    handshake = []

    class Startup:
        def send(self, message):
            assert message.schema.fields == schema.fields
            handshake.append("metadata")

        def recv(self):
            assert handshake == ["metadata"]
            handshake.append("connection")
            return connection

        def close(self):
            if handshake[-1] != "closed":
                handshake.append("closed")

    connect = collector.connect_producer

    def connect_producer(received):
        assert received is connection
        producer = connect(received)
        push = producer.push

        def capture(row):
            if 0 not in failed_env_ids:
                assert manager.state.episode_steps[0] == len(pushes) + 1
            pushes.append(row)
            result = push(row)
            if len(pushes) == 2:
                stop.set()
            return result

        producer.push = capture
        return producer

    monkeypatch.setattr(collector, "connect_producer", connect_producer)
    monkeypatch.setattr(manager, "reset", lambda: (full_resets.append(True), original_reset())[1])
    monkeypatch.setattr(manager.sim, "step", sim_step)
    monkeypatch.setattr(registry.EnvBuildSpec, "make", lambda self, **kw: manager)
    timings = _TimingQueue()
    collector.CollectorWorker(
        env_spec=registry.resolve("supermimic-toy"),
        num_envs=2,
        seed=0,
        action_noise=0.0,
        action_limit=20.0,
        block_steps=2,  # both transitions are retained even when one lane terminates
        agent=agent,
        policy_input_spec=policy_input_spec,
        policy_device="cpu",
        weight_shared=shared,
        weight_params=sender.params,
        stop=stop,
        startup=Startup(),
        timings=timings,
    ).run(WorkerContext())
    assert handshake == ["metadata", "connection", "closed"]
    assert parent_ring.write_completed_count == 2
    _assert_collector_timings(timings, parent_ring.write_completed_count)
    assert len(pushes) == 2
    valid = torch.tensor([env_id not in failed_env_ids for env_id in range(2)])
    assert timings.reports[0].valid_env_ids == tuple(valid.nonzero(as_tuple=True)[0].tolist())
    assert timings.reports[1].valid_env_ids is None
    assert timings.reports[0].completed_episodes.returns == (0.0,) * len(failed_env_ids)
    assert timings.reports[0].completed_episodes.lengths == (1,) * len(failed_env_ids)
    assert timings.reports[1].completed_episodes.returns == ()
    assert timings.reports[1].completed_episodes.lengths == ()
    count = int(valid.sum())
    for name in snapshots[0]:
        torch.testing.assert_close(pushes[0][name][:count], snapshots[0][name][valid])
        assert not pushes[0][name][count:].any()
        torch.testing.assert_close(pushes[1][name], snapshots[1][name])
    # Raw failed targets remain diagnosable, but never enter the fixed-size slot.
    assert torch.isnan(snapshots[0]["s1"][~valid]).all()
    assert torch.isfinite(pushes[0]["s1"]).all()
    assert engine_codes[0].tolist() == [7 if env_id in failed_env_ids else 0 for env_id in range(2)]
    assert engine_codes[1].tolist() == [0, 0]
    assert snapshots[0]["done"].tolist() == (~valid).tolist()
    assert not pushes[0]["done"].any()  # Padding is not a synthetic terminal transition.
    assert pushes[1]["done"].tolist() == [False, False]
    assert pushes[0]["ep_step"].tolist() == [0, 0]
    assert pushes[1]["ep_step"].tolist() == valid.to(torch.int32).tolist()
    assert env.state.episode_steps.tolist() == (valid.to(torch.int32) + 1).tolist()
    # Startup initializes once; the failed lane's ordinary auto-reset is enough.
    assert len(full_resets) == 1


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_cuda_torn_snapshot_keeps_previous_policy_encoder_and_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    device = torch.device("cuda:0")
    policy = Policy(2, 1, 1, hist=1, hidden=(4,)).to(device)
    encoder = torch.nn.BatchNorm1d(2).to(device).eval()
    publication = EncoderPublication(encoder)
    modules = {"policy": policy, **publication.modules}
    norms = policy.normalizers()
    shared = WeightChannelShared(
        InferenceBundleSpec(
            modules=tuple(ModuleSection(k, sum(p.numel() for p in m.parameters())) for k, m in modules.items()),
            normalizers=tuple(NormalizerSection(k, n.mean.numel()) for k, n in norms.items()),
        )
    )
    sender = GpuIpcWeightSender(shared, device)
    receiver = GpuIpcWeightReceiver(shared, sender.params)
    target = Policy(2, 1, 1, hist=1, hidden=(4,)).to(device)
    target_encoder = torch.nn.BatchNorm1d(2).to(device).eval()
    weights = CollectorWeights(receiver, target, target_encoder)

    def publish(value: int) -> None:
        for module in (policy, encoder):
            for tensor in module.state_dict().values():
                tensor.fill_(value)
        publication.prepare()
        sender.publish(modules, {k: NormStatsView(n) for k, n in norms.items()})

    def check(value: int) -> None:
        for module in (target, target_encoder):
            for tensor in module.state_dict().values():
                torch.testing.assert_close(tensor, torch.full_like(tensor, value))

    publish(1)
    weights.load()
    check(1)
    publish(2)
    snapshot = receiver._snapshot

    def interrupt(slot, flat_params, modules):
        snapshot(slot, flat_params, modules)
        shared.seq.add_(1)  # Next writer started before the reader could verify its copy.

    with monkeypatch.context() as patch:
        patch.setattr(receiver, "_snapshot", interrupt)
        weights.load()
    assert receiver.loaded_version == 1
    check(1)
    shared.seq.sub_(1)
    weights.load()
    check(2)
