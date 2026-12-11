# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import platform
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from motrix_rl_builtin.fastsac.async_impl.transport import (
    Control,
    HostTransitionRing,
    HostWeightSender,
    StartupHandshake,
    WeightChannelShared,
    fastsac_inference_bundle_spec,
    fastsac_transition_schema,
)
from motrix_rl_builtin.fastsac.async_impl.worker import CollectorWorker, actor_param_numel
from motrix_rl_builtin.fastsac.wrap import FastSacEnvWrap, FastSacStepResult

from motrix_env_core.array.env import ArrayEnvState, EnvObs
from motrix_env_core.base import EnvCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.direct.env import DirectEnv
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.registry import EnvBuildSpec
from motrix_env_core.renderer import RecordConfig, RenderConfig
from motrix_rl.worker import WorkerRuntime

_NUM_ENVS = 2

_OBS_DIM = 3

_ACT_DIM = 2


def _make_env():
    policy_space = gym.spaces.Box(-np.inf, np.inf, (_OBS_DIM,), dtype=np.float32)
    action_space = gym.spaces.Box(
        low=np.array([-2.0, -1.0], dtype=np.float32),
        high=np.array([2.0, 3.0], dtype=np.float32),
    )
    env = Mock(spec=DirectEnv)
    env.device = torch.device("cpu")
    state = ArrayEnvState(
        obs=EnvObs({"policy": torch.zeros((_NUM_ENVS, _OBS_DIM), dtype=torch.float32)}),
        reward=torch.ones(_NUM_ENVS, dtype=torch.float32),
        terminated=torch.zeros(_NUM_ENVS, dtype=torch.bool),
        truncated=torch.zeros(_NUM_ENVS, dtype=torch.bool),
        episode_steps=torch.zeros(_NUM_ENVS, dtype=torch.int64),
    )
    env.cfg = SimpleNamespace(max_episode_steps=100)
    env.num_envs = _NUM_ENVS
    env.action_space = action_space
    observation_spec = ObservationSpec({"policy": ObservationGroupSpec(policy_space)})

    def read_spec() -> ObservationSpec:
        if not env.initialize.called:
            raise RuntimeError("Observation spec requires initialization")
        return observation_spec

    type(env).observation_spec = PropertyMock(side_effect=read_spec)
    env.state = state
    env.initialize.return_value = state
    env.step.return_value = state
    return env


def _wrap_env(monkeypatch, env, renderer):
    import motrix_rl_builtin.fastsac.wrap as wrap_module

    create_renderer = Mock(return_value=renderer)
    monkeypatch.setattr(wrap_module, "create_renderer", create_renderer)
    recording = RenderConfig(headless=True, record=RecordConfig(path=Path("video.mp4"), fps=30, num_frames=60))
    wrapped = wrap_module.FastSacEnvWrap(env, torch.device("cpu"), render=recording)
    create_renderer.assert_called_once_with(env, recording)
    return wrapped


def test_rl_trainer_supports_sim_backend(monkeypatch) -> None:
    env = _make_env()
    renderer = Mock()
    wrapped = _wrap_env(monkeypatch, env, renderer)

    assert isinstance(wrapped, FastSacEnvWrap)
    env.initialize.assert_not_called()
    initial = wrapped.reset()
    assert wrapped.observation_spec.policy.space.shape == (_OBS_DIM,)
    assert initial[0] is env.initialize.return_value.obs.policy
    env.initialize.assert_called_once_with()
    wrapped.reset()
    assert env.initialize.call_count == 2
    result = wrapped.step(torch.zeros((_NUM_ENVS, _ACT_DIM)))
    assert isinstance(result, FastSacStepResult)
    tensors = (*initial, result.obs, result.critic_obs, result.reward, result.terminated, result.truncated)
    assert all(tensor.device.type == "cpu" for tensor in tensors)
    assert result.final_obs is None
    assert isinstance(result.info, dict)
    wrapped.reset()
    assert env.initialize.call_count == 3

    actions = env.step.call_args.args[0]
    assert isinstance(actions, torch.Tensor)
    assert actions.device.type == "cpu"

    wrapped.render("ignored", ignored=True)
    wrapped.close()
    renderer.render.assert_called_once_with()
    renderer.close.assert_called_once_with()


def test_async_probe_reads_initialized_observation_spec(monkeypatch):
    from motrix_rl_builtin.fastsac.async_impl.train import _read_env_metadata

    env = _make_env()
    renderer = Mock()
    metadata = _read_env_metadata(_wrap_env(monkeypatch, env, renderer))
    assert metadata.observation_spec.policy.space.shape == (_OBS_DIM,)
    assert metadata.action_low == (-2.0, -1.0)
    renderer.close.assert_called_once_with()


def test_fastsac_clips_actions_for_sim_backend() -> None:
    env = _make_env()
    wrapped = FastSacEnvWrap(env, torch.device("cpu"))
    wrapped.reset()
    actions = torch.tensor([[3.0, -2.0], [0.5, 4.0]])

    wrapped.step(actions)

    expected = actions.clamp(torch.from_numpy(env.action_space.low), torch.from_numpy(env.action_space.high))
    actual = env.step.call_args.args[0]
    np.testing.assert_allclose(actual, expected.numpy())


class _AsyncEnv:
    device = torch.device("cpu")

    def __init__(self, cfg: EnvCfg, num_envs: int = 1, backend=None) -> None:
        from motrix_env_core.perf import Perf

        self.perf = Perf()
        self._cfg = cfg
        self._initialized = False
        self._num_envs = num_envs
        self._action_space = gym.spaces.Box(-1.0, 1.0, (_ACT_DIM,), dtype=np.float32)
        self._observation_spec = ObservationSpec(
            {"policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (_OBS_DIM,), dtype=np.float32))}
        )

    @property
    def observation_spec(self) -> ObservationSpec:
        if not self.is_initialized:
            raise RuntimeError("Observation spec requires initialization")
        return self._observation_spec

    @property
    def action_space(self) -> gym.Space:
        return self._action_space

    def apply_action(self, actions, state):
        return state

    def update_state(self, state):
        return state

    @property
    def state(self):
        return self._state

    def initialize(self):
        self._initialized = True
        self._state = self._make_state(0.0)
        return self._state

    def step(self, actions):
        if isinstance(actions, torch.Tensor):
            assert actions.device.type == "cpu"
        self._state = self._make_state(1.0)
        return self._state

    def reset(self, data):
        return self._make_state(0.0).obs, {}


class _AsyncTestEnv(_AsyncEnv, DirectEnv):
    def compute_transition(self, state):
        return state

    def _make_state(self, value: float) -> ArrayEnvState:
        # Torch tensor currency (#157): state fields are torch tensors on the
        # frontend, matching the wrap's expectations after the migration.
        return ArrayEnvState(
            obs=EnvObs({"policy": torch.full((self.num_envs, _OBS_DIM), value, dtype=torch.float32)}),
            reward=torch.full((self.num_envs,), value, dtype=torch.float32),
            terminated=torch.zeros(self.num_envs, dtype=torch.bool),
            truncated=torch.zeros(self.num_envs, dtype=torch.bool),
            episode_steps=torch.zeros(self.num_envs, dtype=torch.int64),
            metrics={"progress": 0.5},
        )


def _async_cfg():
    return SimpleNamespace(
        agent=SimpleNamespace(
            actor_hidden_dim=16,
            log_std_max=2.0,
            log_std_min=-5.0,
            use_tanh=True,
            use_layer_norm=False,
            obs_normalization=False,
            learning_starts=10,
        ),
        trainer=SimpleNamespace(
            async_options=SimpleNamespace(
                idle_sleep_s=0.001,
                weight_poll_interval=1,
                collector_inference_device="cpu",
                collector_compile=False,
                collector_amp=False,
                collector_amp_dtype="fp16",
                learner_cpu_cores=None,
                collector_cpu_cores=None,
            )
        ),
    )


def _collect_in_spawn(tmp_path) -> tuple[torch.Tensor, ...]:
    cfg = _async_cfg()
    dims = (_OBS_DIM, _OBS_DIM, _ACT_DIM)
    action_scale = torch.ones(_ACT_DIM)
    action_bias = torch.zeros(_ACT_DIM)
    ring = HostTransitionRing(fastsac_transition_schema(*dims), 2, _NUM_ENVS)
    weights = WeightChannelShared(
        fastsac_inference_bundle_spec(_OBS_DIM, actor_param_numel(cfg, dims, action_scale, action_bias))
    )
    control = Control()
    ctx = mp.get_context("spawn")
    collector_data_queue = ctx.Queue(maxsize=2)
    weight_tx = HostWeightSender(weights)
    # Ship the real handshake messages: weight slots (publisher learner) and
    # ring slots (draining learner; None for the host HostTransitionRing).
    handshake = StartupHandshake(ctx, num_collectors=1, barrier=False)
    handshake.ship_weight_slots(0, weight_tx.params)
    handshake.ship_ring_slots(0, None)

    env_cls = _AsyncTestEnv
    env_spec = EnvBuildSpec(env_cls, EnvCfg(scene=SceneCfg()))
    handle = CollectorWorker(
        env_spec=env_spec,
        cfg=cfg,
        num_envs=_NUM_ENVS,
        dims=dims,
        action_scale=action_scale,
        action_bias=action_bias,
        ring=ring,
        weights=weights,
        control=control,
        collector_data_queue=collector_data_queue,
        num_iterations=1,
        logging_interval=1,
        is_resume=False,
        seed=7,
        handshake=handshake,
        collector_device=torch.device("cpu"),
    ).start(ctx, runtime=WorkerRuntime(seed=7, log_path=tmp_path / "collector0.log"))
    try:
        handle.join(timeout=15)
        if handle.is_alive:
            handle.terminate()
            handle.join(timeout=5)
            pytest.fail("collector process did not exit")
        handle.check()
        assert handle.exitcode == 0
    finally:
        collector_data_queue.close()
        handle.close()

    assert control.collector_steps == 1
    count, views = ring.read_span()
    assert count >= 1
    return tuple(views[name].clone() for name in ("obs", "critic_obs", "actions", "rewards", "dones", "truncations"))


@pytest.mark.integration
@pytest.mark.skipif(
    platform.machine().lower() not in {"amd64", "x86_64"},
    reason="FastSAC async shared memory currently supports x86-64 only",
)
def test_fastsac_async_supports_sim_backends(tmp_path) -> None:
    slot = _collect_in_spawn(tmp_path)

    obs, critic_obs, _actions, rewards, dones, truncations = slot
    assert all(
        (tensor.device.type, tensor.dtype, tensor.shape[1]) == ("cpu", torch.float32, _NUM_ENVS)
        for tensor in (obs, critic_obs, _actions, rewards)
    )
    assert all(
        (tensor.device.type, tensor.dtype, tensor.shape[1]) == ("cpu", torch.int64, _NUM_ENVS)
        for tensor in (dones, truncations)
    )
    # A transition slot stores the PRE-step observation (s_t; the replay
    # buffer derives next_obs from the successive slot) plus the post-step
    # reward: init obs is 0.0 and the single step's reward is 1.0.
    torch.testing.assert_close(obs, torch.full_like(obs, 0.0))
    torch.testing.assert_close(critic_obs, torch.full_like(critic_obs, 0.0))
    torch.testing.assert_close(rewards, torch.full_like(rewards, 1.0))
    assert not dones.any()
    assert not truncations.any()


@pytest.mark.parametrize("recording", [False, True])
def test_async_env_builder_separates_env_render_settings_and_recording(monkeypatch, recording):
    import motrix_rl_builtin.fastsac.async_impl.worker as worker

    options = RenderConfig(
        headless=True,
        record=(
            RecordConfig(width=640, height=480, path=Path("video.mp4"), fps=30, num_frames=60) if recording else None
        ),
    )
    env = _make_env()
    spec = Mock()
    spec.make.return_value = env
    wrapper = Mock()
    monkeypatch.setattr(worker, "FastSacEnvWrap", wrapper)
    device = torch.device("cpu")

    result = worker.build_env(spec, 2, device, render=options, mode="play", seed=7)

    spec.make.assert_called_once_with(
        num_envs=2,
        mode="play",
        seed=7,
        headless=True,
        record=options.record,
        sim_device=None,
    )
    wrapper.assert_called_once_with(env, device, render=options)
    assert result is wrapper.return_value


def test_sync_env_builder_separates_env_render_settings_and_recording(monkeypatch):
    import motrix_rl_builtin.fastsac.sync.train as train

    recording = RenderConfig(
        headless=True,
        record=RecordConfig(width=640, height=480, path=Path("video.mp4"), fps=30, num_frames=60),
    )
    env = _make_env()
    spec = Mock()
    spec.make.return_value = env
    device = torch.device("cpu")
    instance = SimpleNamespace(_env_spec=spec, _context=SimpleNamespace(seed=7), _device=lambda sim_device: device)
    wrapper = Mock()
    monkeypatch.setattr(train, "FastSacEnvWrap", wrapper)

    result = train.Trainer._make_env(instance, 2, render=recording, mode="play")

    spec.make.assert_called_once_with(
        num_envs=2,
        mode="play",
        seed=7,
        headless=True,
        record=recording.record,
    )
    wrapper.assert_called_once_with(env, device, render=recording)
    assert result is wrapper.return_value


@pytest.mark.parametrize(
    ("simulation", "configured", "expected"),
    [("cuda:1", None, "cuda:1"), ("cuda:1", "cuda:0", "cuda:0"), ("cpu", None, "cuda:0")],
)
def test_async_play_places_wrapper_and_agent_on_selected_device(monkeypatch, simulation, configured, expected):
    from motrix_rl_builtin.fastsac.async_impl import train, worker

    trainer = object.__new__(train.Trainer)
    trainer._env_spec = Mock()
    trainer._env_spec.make.return_value.device = torch.device(simulation)
    trainer._rlcfg = SimpleNamespace(device=configured, agent=Mock())
    trainer._context = SimpleNamespace(seed=7)
    trainer._writer = None
    monkeypatch.setattr(worker, "resolve_default_device", lambda: torch.device("cuda:0"))
    monkeypatch.setattr(worker, "FastSacEnvWrap", lambda env, device, render: Mock(device=device))
    monkeypatch.setattr(trainer, "_dims", lambda env: (3, 3, 1, 1, 0))
    make_agent = Mock()
    monkeypatch.setattr(train, "FastSacAgent", make_agent)

    env = trainer._make_env(2, render=None, mode="play")
    trainer._make_agent(env)
    assert env.device == make_agent.call_args.kwargs["device"] == torch.device(expected)
