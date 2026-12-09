# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import sys
import time
from types import SimpleNamespace

import pytest
import torch
from motrix_rl_builtin.fastsac.async_impl.collector import Collector
from motrix_rl_builtin.fastsac.async_impl.transport import (
    Control,
    FinalObsStorage,
    HostTransitionRing,
    HostWeightReceiver,
    HostWeightSender,
    WeightChannelShared,
    fastsac_inference_bundle_spec,
    fastsac_transition_schema,
)
from motrix_rl_builtin.fastsac.buffer import EmpiricalNormalization
from motrix_rl_builtin.fastsac.networks import Actor
from motrix_rl_builtin.fastsac.wrap import FastSacStepResult

from motrix_env_core.array.env import EnvObs, FinalObs
from motrix_env_core.metrics import CollectedMetrics
from motrix_env_core.perf import Perf

_NUM_ENVS = 8
_OBS_DIM = 6
_CRITIC_OBS_DIM = 9
_ACT_DIM = 3


class _CpuEnv:
    """Wrapper stand-in: the collector reads the original env via ``.env``."""

    device = torch.device("cpu")

    def __init__(self):
        self.perf = Perf()
        self.num_envs = _NUM_ENVS
        self.last_actions = None
        self.metrics = {}

    @property
    def env(self):
        return self

    @property
    def state(self):
        return self

    def process_metrics(self) -> dict[str, float]:
        return dict(self.metrics)

    def stage_frames(self, obs, critic_obs):
        return EnvObs({"policy": obs.clone(), "value": critic_obs.clone()})

    def final_frames(self, result):
        return result.final_obs

    def reset(self):
        return torch.zeros(_NUM_ENVS, _OBS_DIM), torch.zeros(_NUM_ENVS, _CRITIC_OBS_DIM)

    def step(self, actions):
        assert actions.device.type == "cpu"
        self.last_actions = actions.clone()
        return FastSacStepResult(
            obs=torch.ones(_NUM_ENVS, _OBS_DIM),
            critic_obs=torch.ones(_NUM_ENVS, _CRITIC_OBS_DIM),
            reward=torch.ones(_NUM_ENVS),
            terminated=torch.zeros(_NUM_ENVS, dtype=torch.bool),
            truncated=torch.zeros(_NUM_ENVS, dtype=torch.bool),
            final_obs=None,
            info={},
        )


class _PerfEnv(_CpuEnv):
    """Env exposing the core Perf contract the collector's panel hooks into."""

    def __init__(self):
        super().__init__()
        self.perf = Perf()

    def step(self, actions):
        with self.perf.scope("step"):
            with self.perf.scope("apply_action"):
                pass
            with self.perf.scope("physics"):
                with self.perf.scope("read"):
                    result = super().step(actions)
        return result


def _cfg(device: str, *, compile: bool = False, amp: bool = False):
    return SimpleNamespace(
        agent=SimpleNamespace(
            actor_hidden_dim=32,
            log_std_max=0.0,
            log_std_min=-5.0,
            use_tanh=True,
            use_layer_norm=True,
            obs_normalization=True,
            learning_starts=0,
        ),
        trainer=SimpleNamespace(
            async_options=SimpleNamespace(
                collector_inference_device=device,
                collector_compile=compile,
                collector_amp=amp,
                collector_amp_dtype="fp16",
                weight_poll_interval=1,
            )
        ),
    )


def _source_policy():
    actor = Actor(
        n_obs=_OBS_DIM,
        n_act=_ACT_DIM,
        hidden_dim=32,
        log_std_max=0.0,
        log_std_min=-5.0,
        use_tanh=True,
        use_layer_norm=True,
        action_scale=torch.tensor([1.0, 2.0, 3.0]),
        action_bias=torch.tensor([0.0, 0.5, -0.5]),
        device="cpu",
    )
    torch.manual_seed(11)
    with torch.no_grad():
        for param in actor.parameters():
            param.uniform_(-0.1, 0.1)
    normalizer = EmpiricalNormalization(_OBS_DIM, device="cpu")
    normalizer._mean.fill_(0.25)
    normalizer._std.fill_(1.5)
    normalizer._var.fill_(2.25)
    normalizer.count.fill_(123)
    return actor, normalizer


def _collector(device: str, *, compile: bool = False, amp: bool = False):
    env = _CpuEnv()
    cfg = _cfg(device, compile=compile, amp=amp)
    ring = HostTransitionRing(fastsac_transition_schema(_OBS_DIM, _CRITIC_OBS_DIM, _ACT_DIM), 2, _NUM_ENVS)
    source_actor, source_normalizer = _source_policy()
    shared = WeightChannelShared(
        fastsac_inference_bundle_spec(_OBS_DIM, sum(p.numel() for p in source_actor.parameters()))
    )
    weight_tx = HostWeightSender(shared)
    weight_rx = HostWeightReceiver(shared, weight_tx.params)
    weight_tx.publish({"actor": source_actor}, {"obs": source_normalizer})
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and resolved_device.index is None:
        resolved_device = torch.device("cuda", torch.cuda.current_device())
    collector = Collector(
        env,
        cfg,
        _OBS_DIM,
        _ACT_DIM,
        source_actor.action_scale,
        source_actor.action_bias,
        ring,
        weight_rx,
        Control(),
        collector_device=resolved_device,
    )
    collector.reset(*collector.env.reset())
    collector.sync_weights()
    return collector, source_actor, source_normalizer, weight_tx


def test_weight_publish_prepares_params_before_opening_seqlock_write(monkeypatch) -> None:
    actor, normalizer = _source_policy()
    shared = WeightChannelShared(
        fastsac_inference_bundle_spec(_OBS_DIM, sum(param.numel() for param in actor.parameters()))
    )
    weight_tx = HostWeightSender(shared)
    weight_rx = HostWeightReceiver(shared, weight_tx.params)
    weight_channel_module = sys.modules[WeightChannelShared.__module__]
    original_flatten = weight_channel_module.flatten_params
    observed_sequences = []

    def observe_flatten(module):
        observed_sequences.append(int(weight_tx.shared.seq[0]))
        return original_flatten(module)

    monkeypatch.setattr(weight_channel_module, "flatten_params", observe_flatten)
    weight_tx.publish({"actor": actor}, {"obs": normalizer})
    weight_tx.publish({"actor": actor}, {"obs": normalizer})

    assert observed_sequences == [0, 2]
    assert weight_tx.version == 2
    assert weight_rx.version == 2
    assert weight_rx.lag == 2


def test_seqlock_read_is_nonblocking_during_publish() -> None:
    """A mid-publish (odd seq) poll returns the current version immediately.

    Contract: the collector never busy-waits for the learner's publish window
    (it spans the learner's in-flight gradient kernels); weights are
    eventually consistent and the next poll picks up the new version.
    """
    actor, normalizer = _source_policy()
    shared = WeightChannelShared(
        fastsac_inference_bundle_spec(_OBS_DIM, sum(param.numel() for param in actor.parameters()))
    )
    weight_tx = HostWeightSender(shared)
    weight_rx = HostWeightReceiver(shared, weight_tx.params)
    weight_tx.publish({"actor": actor}, {"obs": normalizer})

    shared.seq[0] = 3  # simulate a publish in progress (odd)
    start = time.perf_counter()
    version, wait_writer_s, _, _ = weight_rx.maybe_load({"actor": actor}, {"obs": normalizer})
    elapsed = time.perf_counter() - start

    assert version == 0  # keeps the receiver's current version (nothing loaded yet)
    assert wait_writer_s == 0.0
    assert elapsed < 1.0  # returned immediately, did not spin until seq closes

    shared.seq[0] = 4  # publish completed
    version, _, _, _ = weight_rx.maybe_load({"actor": actor}, {"obs": normalizer})
    assert version == 2  # picked up on the next poll


def test_collector_explicit_cpu_placement_and_timing() -> None:
    collector, source_actor, source_normalizer, _ = _collector("cpu")

    assert collector.device.type == "cpu"
    assert collector.obs.device.type == "cpu"
    assert all(param.device.type == "cpu" for param in collector.actor.parameters())
    assert not collector.weights._param_staging.is_pinned()
    assert all(not buffer.is_pinned() for buffer in collector.weights._norm_staging)
    torch.testing.assert_close(
        torch.cat([p.detach().flatten() for p in collector.actor.parameters()]),
        torch.cat([p.detach().flatten() for p in source_actor.parameters()]),
    )
    torch.testing.assert_close(collector.obs_normalizer._mean, source_normalizer._mean)

    assert collector.step_once()
    stats = collector.snapshot_stats()
    timings = {node.name: node for node in stats.timings.roots[0].children}
    assert stats.timings.roots[0].total_s >= 0.0
    assert timings["sample_actions"].total_s >= 0.0
    assert timings["sync"].total_s >= 0.0
    assert {node.name for node in timings["sync"].children} <= {"wait_writer", "host_snapshot", "actor_load"}
    assert all(node.total_s > 0.0 and node.calls == 1 for node in timings["sync"].children)
    assert stats.collector_id == collector.collector_id
    assert stats.episodes == 0
    assert stats.mean_return is None
    assert stats.mean_episode_length is None
    assert stats.diagnostics == {"policy_lag": 0.0}
    assert collector.ring.data["obs"].device.type == "cpu"
    assert collector.ring.data["critic_obs"].device.type == "cpu"


def test_collector_snapshot_preserves_episode_means_and_resets_reward_window() -> None:
    collector, _, _, weight_tx = _collector("cpu")
    # Earlier episodes leave the recent window but remain in the cumulative count.
    done = torch.zeros(_NUM_ENVS, dtype=torch.bool)
    done[:2] = True
    for length, episode_return in ((100, 100.0), (3, 2.0), (7, 6.0)):
        repeats = 1 if length == 100 else 25
        for _ in range(repeats):
            for step in range(length):
                collector._metrics.record_step(
                    reward=torch.full((_NUM_ENVS,), episode_return if step == length - 1 else 0.0),
                    done=done if step == length - 1 else torch.zeros_like(done),
                    reward_terms={},
                    episode_metrics={},
                )
    for value in (2.0, 4.0):
        collector._metrics.record_step(
            reward=torch.zeros(_NUM_ENVS),
            done=torch.zeros_like(done),
            reward_terms={"alive": torch.tensor([value])},
            episode_metrics={},
        )
    collector.env.metrics = {"error": 0.25}
    weight_tx.publish({"actor": collector.actor}, {"obs": collector.obs_normalizer})

    stats = collector.snapshot_stats()
    assert stats.episodes == 102
    assert stats.mean_return == 4.0
    assert stats.mean_episode_length == 5.0
    assert stats.reward_terms == {"alive": 3.0}
    assert stats.env_metrics == CollectedMetrics(gauges={"error": 0.25})
    assert stats.diagnostics == {"policy_lag": 1.0}

    collector.env.metrics["error"] = 0.5
    next_stats = collector.snapshot_stats()
    assert next_stats.episodes == stats.episodes
    assert next_stats.mean_return == stats.mean_return
    assert next_stats.mean_episode_length == stats.mean_episode_length
    assert next_stats.reward_terms == {}
    assert stats.env_metrics == CollectedMetrics(gauges={"error": 0.25})
    assert next_stats.env_metrics == CollectedMetrics(gauges={"error": 0.5})


def test_collector_reports_env_step_substage_timing() -> None:
    env = _PerfEnv()
    cfg = _cfg("cpu")
    ring = HostTransitionRing(fastsac_transition_schema(_OBS_DIM, _CRITIC_OBS_DIM, _ACT_DIM), 2, _NUM_ENVS)
    source_actor, source_normalizer = _source_policy()
    shared = WeightChannelShared(
        fastsac_inference_bundle_spec(_OBS_DIM, sum(p.numel() for p in source_actor.parameters()))
    )
    weight_tx = HostWeightSender(shared)
    weight_rx = HostWeightReceiver(shared, weight_tx.params)
    weight_tx.publish({"actor": source_actor}, {"obs": source_normalizer})
    collector = Collector(
        env,
        cfg,
        _OBS_DIM,
        _ACT_DIM,
        source_actor.action_scale,
        source_actor.action_bias,
        ring,
        weight_rx,
        Control(),
        collector_device=torch.device("cpu"),
    )
    collector.reset(*collector.env.reset())
    collector.sync_weights()

    assert collector.step_once()
    stats = collector.snapshot_stats()

    timings = {node.name: node for node in stats.timings.roots[0].children}
    env_step = timings["env_step"]
    substages = {node.name: node for node in env_step.children}
    assert set(substages) == {"apply_action", "physics"}
    assert substages["apply_action"].total_s >= 0.0
    # Preserve nested scopes without adding their cost to the inclusive parent.
    assert substages["physics"].children[0].name == "read"
    assert substages["physics"].children[0].total_s >= 0.0
    # Sub-stage aggregation is windowed like the other timings.
    assert env.perf.snapshot() == ()
    next_stats = collector.snapshot_stats()
    assert next_stats.timings.roots == ()
    collector.close()
    assert not env.perf.enabled


def test_collector_uses_resolved_device_without_config_re_resolution() -> None:
    env = _CpuEnv()
    cfg = _cfg("meta")
    ring = HostTransitionRing(fastsac_transition_schema(_OBS_DIM, _CRITIC_OBS_DIM, _ACT_DIM), 2, _NUM_ENVS)
    collector = Collector(
        env,
        cfg,
        _OBS_DIM,
        _ACT_DIM,
        torch.ones(_ACT_DIM),
        torch.zeros(_ACT_DIM),
        ring,
        None,
        Control(),
        collector_device=torch.device("cpu"),
    )
    assert collector.device == torch.device("cpu")


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA collector test requires a GPU")
def test_cuda_collector_uses_flat_weight_copy_and_reuses_staging() -> None:
    collector, source_actor, source_normalizer, weight_tx = _collector("cuda")

    assert collector.device.type == "cuda"
    assert collector.obs.device.type == "cpu"
    assert all(param.device.type == "cuda" for param in collector.actor.parameters())
    assert collector.obs_normalizer._mean.device.type == "cuda"
    assert collector.ring.data["obs"].device.type == "cpu"
    assert collector.ring.data["critic_obs"].device.type == "cpu"
    assert (
        collector._flat_params.untyped_storage().data_ptr()
        == next(collector.actor.parameters()).untyped_storage().data_ptr()
    )
    torch.testing.assert_close(
        collector._flat_params.cpu(), torch.cat([p.detach().flatten() for p in source_actor.parameters()])
    )
    torch.testing.assert_close(collector.obs_normalizer._mean.cpu(), source_normalizer._mean)

    with torch.no_grad():
        source_actor.fc_mu.bias.add_(0.25)
        source_normalizer._mean.add_(0.5)
    weight_tx.publish({"actor": source_actor}, {"obs": source_normalizer})
    assert collector.policy_lag == 1
    collector.sync_weights()
    assert collector.policy_lag == 0
    torch.testing.assert_close(
        collector._flat_params.cpu(), torch.cat([p.detach().flatten() for p in source_actor.parameters()])
    )
    torch.testing.assert_close(collector.obs_normalizer._mean.cpu(), source_normalizer._mean)

    pointers = (
        collector._obs_host.data_ptr(),
        collector._obs_device.data_ptr(),
        collector._actions_host.data_ptr(),
        collector.weights._param_staging.data_ptr(),
        *(buffer.data_ptr() for buffer in collector.weights._norm_staging),
        collector._flat_params.data_ptr(),
    )

    def check_policy_placement(module, inputs):
        assert torch.empty(0).device == collector.device
        assert torch.cuda.current_stream().device == collector.device

    with collector.actor.net.register_forward_pre_hook(check_policy_placement):
        first = collector._infer(torch.randn(_NUM_ENVS, _OBS_DIM))
    assert torch.empty(0).device.type == "cpu"
    second = collector._infer(torch.randn(_NUM_ENVS, _OBS_DIM))
    assert first.data_ptr() == second.data_ptr() == collector._actions_host.data_ptr()
    assert pointers == (
        collector._obs_host.data_ptr(),
        collector._obs_device.data_ptr(),
        collector._actions_host.data_ptr(),
        collector.weights._param_staging.data_ptr(),
        *(buffer.data_ptr() for buffer in collector.weights._norm_staging),
        collector._flat_params.data_ptr(),
    )


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA collector test requires a GPU")
def test_cuda_fp32_deterministic_matches_cpu() -> None:
    cpu_collector, _, _, _ = _collector("cpu")
    cuda_collector, _, _, _ = _collector("cuda")
    obs = torch.randn(_NUM_ENVS, _OBS_DIM)

    cpu_actions = cpu_collector._policy.deterministic(obs)
    cuda_actions = cuda_collector._policy.deterministic(obs.to(cuda_collector.device)).cpu()

    torch.testing.assert_close(cuda_actions, cpu_actions, rtol=2e-4, atol=2e-4)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA collector test requires a GPU")
def test_compiled_cuda_stochastic_actions_change_and_stay_in_bounds() -> None:
    collector, _, _, _ = _collector("cuda", compile=True)
    collector.warmup_inference()
    obs = torch.randn(_NUM_ENVS, _OBS_DIM)

    first = collector._infer(obs).clone()
    second = collector._infer(obs).clone()

    assert torch.isfinite(first).all()
    assert torch.isfinite(second).all()
    assert not torch.equal(first, second)
    low = collector._action_bias - collector._action_scale
    high = collector._action_bias + collector._action_scale
    assert torch.all(first >= low)
    assert torch.all(first <= high)
    assert torch.all(second >= low)
    assert torch.all(second <= high)


class _BackpressureEnv(_CpuEnv):
    num_envs = 2

    def __init__(self):
        self.perf = Perf()
        self.steps = 0
        self.outputs = None
        self.metrics = {"error": 1.0}

    @property
    def env(self):
        return self

    def reset(self):
        return torch.zeros(2, 3), torch.zeros(2, 3)

    def step(self, actions):
        self.steps += 1
        self.outputs = FastSacStepResult(
            obs=torch.full((2, 3), 2.0),
            critic_obs=torch.full((2, 3), 3.0),
            reward=torch.tensor([1.0, 2.0]),
            terminated=torch.zeros(2, dtype=torch.bool),
            truncated=torch.tensor([False, True]),
            final_obs=FinalObs(torch.tensor([1]), EnvObs({"policy": torch.full((1, 3), 7.0)})),
            info={"Reward": {"alive": torch.ones(2)}, "metrics": {"error": 1.0}},
        )
        return self.outputs


def _backpressure_collector(*, capacity=16):
    cfg = SimpleNamespace(
        agent=SimpleNamespace(
            actor_hidden_dim=16,
            log_std_max=2.0,
            log_std_min=-5.0,
            use_tanh=True,
            use_layer_norm=True,
            obs_normalization=False,
            learning_starts=0,
        ),
        trainer=SimpleNamespace(
            async_options=SimpleNamespace(
                collector_inference_device="cpu",
                collector_compile=False,
                collector_amp=False,
                collector_amp_dtype="fp16",
                weight_poll_interval=100,
            )
        ),
    )
    env, control = _BackpressureEnv(), Control()
    store = FinalObsStorage(capacity, env.num_envs, 3, 3)
    ring = HostTransitionRing(fastsac_transition_schema(3, 3, 1), capacity, env.num_envs, payload_store=store)
    collector = Collector(
        env,
        cfg,
        3,
        1,
        torch.ones(1),
        torch.zeros(1),
        ring,
        SimpleNamespace(lag=0),
        control,
        collector_device=torch.device("cpu"),
    )
    collector.reset(*collector.env.reset())
    actions = torch.full((2, 1), 0.25)
    calls = []
    collector._sample_actions = lambda warming: calls.append(warming) or actions
    return collector, env, ring, control, actions, calls


def test_payload_backpressure_gates_before_actions_and_resumes_without_dropped_steps(monkeypatch):
    collector, env, ring, control, _, calls = _backpressure_collector()
    original_step = env.step

    def tagged_step(actions):
        result = original_step(actions)
        result.obs.fill_(env.steps)
        result.critic_obs.fill_(100 + env.steps)
        result.final_obs.obs.policy.fill_(1000 + env.steps)
        return result

    monkeypatch.setattr(env, "step", tagged_step)
    pushes = []
    original_push = ring.push

    def push_once(*fields, **kwargs):
        pushes.append(original_push(*fields, **kwargs))
        return pushes[-1]

    monkeypatch.setattr(ring, "push", push_once)
    # Each result owns one terminal row. Leave fewer than num_envs rows free:
    # even though this env would fit, the next step may truncate every env.
    published = ring.payload_store.capacity - env.num_envs + 1
    for _ in range(published):
        assert collector.step_once()
    assert ring.size() < ring.capacity
    assert ring.is_full()
    obs_before = collector.obs.clone()
    stats = collector.snapshot_stats()
    assert stats.episodes == published
    assert stats.mean_return == 2.0
    assert stats.mean_episode_length == 1.0
    assert stats.reward_terms == {"alive": 1.0}
    for _ in range(3):
        assert not collector.step_once()
    assert env.steps == len(calls) == len(pushes) == published
    assert all(pushes)
    assert control.collector_steps == published
    blocked_stats = collector.snapshot_stats()
    assert blocked_stats.episodes == published
    assert blocked_stats.reward_terms == {}
    assert blocked_stats.timings.roots == ()
    torch.testing.assert_close(collector.obs, obs_before)

    count, fields = ring.read_span()
    payloads = ring.read_payload_span(count)
    assert count == published
    torch.testing.assert_close(fields["obs"][:, 0, 0], torch.arange(published, dtype=torch.float32))
    ring.commit_reads(1)
    assert not ring.is_full()
    assert collector.step_once()
    assert env.steps == len(calls) == len(pushes) == published + 1
    assert all(pushes)
    assert control.collector_steps == published + 1
    resumed_stats = collector.snapshot_stats()
    assert resumed_stats.episodes == published + 1
    assert resumed_stats.mean_return == 2.0
    assert resumed_stats.mean_episode_length == 1.0
    assert resumed_stats.reward_terms == {"alive": 1.0}
    count, fields = ring.read_span()
    assert count == published
    torch.testing.assert_close(fields["obs"][:, 0, 0], torch.arange(1, published + 1, dtype=torch.float32))
    resumed_payloads = ring.read_payload_span(count)
    for offset, payload in enumerate(resumed_payloads, start=2):
        torch.testing.assert_close(payload.obs, torch.full((1, 3), float(1000 + offset)))
    # Previously read owned snapshots survive acknowledgement and publication.
    torch.testing.assert_close(payloads[0].obs, torch.full((1, 3), 1001.0))


def test_published_step_owns_transition_and_final_payload_buffers():
    collector, env, ring, control, actions, calls = _backpressure_collector()
    initial_obs, initial_critic = collector.obs, collector.critic_obs
    assert collector.step_once()
    torch.testing.assert_close(collector.obs, torch.full((2, 3), 2.0))
    stats = collector.snapshot_stats()
    assert stats.mean_return == 2.0
    assert stats.mean_episode_length == 1.0
    assert stats.episodes == 1
    assert stats.reward_terms == {"alive": 1.0}
    assert stats.env_metrics == CollectedMetrics(gauges={"error": 1.0})
    assert env.steps == len(calls) == control.collector_steps == 1

    # The environment, action staging, and previous observations may all be
    # reused as soon as step_once returns: the published slot owns its data.
    initial_obs.fill_(99)
    initial_critic.fill_(99)
    actions.fill_(99)
    result = env.outputs
    for tensor in (result.obs, result.critic_obs, result.reward, result.terminated, result.truncated):
        tensor.fill_(True if tensor.dtype == torch.bool else 99)
    result.final_obs.env_ids.fill_(0)
    result.final_obs.obs.policy.fill_(99)
    count, fields = ring.read_span()
    assert count == 1
    expected = (
        torch.zeros(2, 3),
        torch.zeros(2, 3),
        torch.full((2, 1), 0.25),
        torch.tensor([1.0, 2.0]),
        torch.zeros(2, dtype=torch.long),
        torch.tensor([0, 1]),
    )
    for actual, wanted in zip(fields.values(), expected):
        torch.testing.assert_close(actual[0], wanted)
    payload = ring.read_payload_span(count)[0]
    assert payload.env_ids.tolist() == [1]
    torch.testing.assert_close(payload.obs, torch.full((1, 3), 7.0))
    torch.testing.assert_close(payload.critic_obs, torch.full((1, 3), 7.0))


def test_transition_ring_full_gates_before_actions_and_resumes():
    collector, env, ring, control, _, calls = _backpressure_collector(capacity=1)
    assert collector.step_once()
    assert ring.is_full()
    for _ in range(3):
        assert not collector.step_once()
    assert env.steps == len(calls) == control.collector_steps == 1
    assert ring.write_completed_count == 1
    ring.commit_reads(1)
    assert not ring.is_full()
    assert collector.step_once()
    assert env.steps == len(calls) == control.collector_steps == 2
    assert ring.write_completed_count == 2
