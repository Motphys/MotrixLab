# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import gymnasium as gym
import numpy as np
import pytest
import torch

from motrix_env_core.array.env import ArrayEnvState, EnvObs
from motrix_env_core.direct.env import DirectEnv
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.renderer import RecordConfig, RenderConfig

_TRAINERS = ["skrl.torch", "skrl.jax"]


_NUM_ENVS = 2


_OBS_DIM = 3


_ACT_DIM = 2


def _make_env(history_length: int = 1, value_dim: int | None = None, *, device: str = "cpu") -> Mock:
    policy_space = gym.spaces.Box(-np.inf, np.inf, (_OBS_DIM,), dtype=np.float32)
    action_space = gym.spaces.Box(
        low=np.array([-2.0, -1.0], dtype=np.float32),
        high=np.array([2.0, 3.0], dtype=np.float32),
    )
    groups = {"policy": ObservationGroupSpec(policy_space, history_length)}
    observations = {"policy": torch.zeros((_NUM_ENVS, _OBS_DIM * history_length), dtype=torch.float32, device=device)}
    if value_dim is not None:
        groups["value"] = ObservationGroupSpec(
            gym.spaces.Box(-np.inf, np.inf, (value_dim,), dtype=np.float32), history_length
        )
        observations["value"] = torch.zeros((_NUM_ENVS, value_dim * history_length), dtype=torch.float32, device=device)
    observation_spec = ObservationSpec(groups)
    env = Mock(spec=DirectEnv)
    env.device_context.side_effect = lambda: DirectEnv.device_context(env)
    env.device = torch.device(device)
    state = ArrayEnvState(
        obs=EnvObs(observations),
        reward=torch.ones(_NUM_ENVS, dtype=torch.float32, device=device),
        terminated=torch.zeros(_NUM_ENVS, dtype=torch.bool, device=device),
        truncated=torch.zeros(_NUM_ENVS, dtype=torch.bool, device=device),
        episode_steps=torch.zeros(_NUM_ENVS, dtype=torch.int64, device=device),
    )
    env.cfg = SimpleNamespace(max_episode_steps=100)
    env.num_envs = _NUM_ENVS
    env.action_space = action_space

    def read_spec() -> ObservationSpec:
        if not env.initialize.called:
            raise RuntimeError("Observation spec requires initialization")
        return observation_spec

    type(env).observation_spec = PropertyMock(side_effect=read_spec)
    env.state = state
    env.initialize.return_value = state
    env.step.return_value = state
    return env


def _wrap_env(monkeypatch, trainer: str, env, renderer):
    pytest.importorskip("skrl")
    if trainer == "skrl.jax":
        pytest.importorskip("jax")
    package = {"skrl.torch": "motrix_rl_skrl.torch", "skrl.jax": "motrix_rl_skrl.jax"}[trainer]
    wrapper_module = importlib.import_module(f"{package}.wrap")
    create_renderer = Mock(return_value=renderer)
    monkeypatch.setattr(wrapper_module, "create_renderer", create_renderer)
    trainer_module = importlib.import_module(package)
    recording = RenderConfig(headless=True, record=RecordConfig(path=Path("video.mp4"), fps=30, num_frames=60))
    wrapped = trainer_module.wrap_env(env, render=recording)
    create_renderer.assert_called_once_with(env, recording)
    return wrapped


@pytest.mark.parametrize("trainer", _TRAINERS)
@pytest.mark.parametrize(("history_length", "value_dim"), [(1, None), (2, 5)])
def test_rl_trainer_supports_sim_backend(monkeypatch, trainer: str, history_length: int, value_dim: int | None) -> None:
    env = _make_env(history_length, value_dim)
    renderer = Mock()
    wrapped = _wrap_env(monkeypatch, trainer, env, renderer)
    env.initialize.assert_not_called()
    obs, _ = wrapped.reset()
    assert wrapped.observation_space.shape == (_OBS_DIM * history_length,)
    assert wrapped.state_space.shape == ((value_dim or _OBS_DIM) * history_length,)
    assert wrapped.state().shape == (_NUM_ENVS, (value_dim or _OBS_DIM) * history_length)
    env.initialize.assert_called_once_with()
    obs, _ = wrapped.reset()
    assert env.initialize.call_count == 2

    if trainer == "skrl.torch":
        result = wrapped.step(torch.zeros((_NUM_ENVS, _ACT_DIM), device=wrapped.device))
        assert all(tensor.device == wrapped.device for tensor in (obs, *result[:4]))
    elif trainer == "skrl.jax":
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
        result = wrapped.step(jnp.zeros((_NUM_ENVS, _ACT_DIM)))
        assert all(isinstance(array, jax.Array) for array in (obs, *result[:4]))
        assert all(array.device == wrapped.device for array in (obs, *result[:4]))
    assert env.initialize.call_count == 2
    wrapped.reset()
    assert env.initialize.call_count == 3
    actions = env.step.call_args.args[0]
    assert isinstance(actions, torch.Tensor)
    assert actions.device.type == "cpu"

    wrapped.render("ignored", ignored=True)
    wrapped.close()
    renderer.render.assert_called_once_with()
    renderer.close.assert_called_once_with()


@pytest.mark.integration
def test_jax_cuda_step_preserves_outputs_when_environment_reuses_buffers(monkeypatch):
    jax = pytest.importorskip("jax")
    if not torch.cuda.is_available() or jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA in both Torch and JAX")

    env = _make_env(device="cuda:0")
    wrapped = _wrap_env(monkeypatch, "skrl.jax", env, None)

    def step(_actions):
        state = env.state
        state.reward.add_(1)
        state.terminated.logical_not_()
        state.truncated.logical_not_()
        return state

    env.step.side_effect = step
    actions = jax.numpy.zeros((_NUM_ENVS, _ACT_DIM), device=wrapped.device)
    _, first_reward, first_terminated, first_truncated, _ = wrapped.step(actions)
    _, second_reward, second_terminated, second_truncated, _ = wrapped.step(actions)

    np.testing.assert_array_equal(second_reward, 3.0)
    np.testing.assert_array_equal(second_terminated, False)
    np.testing.assert_array_equal(second_truncated, False)
    np.testing.assert_array_equal(first_reward, 2.0)
    np.testing.assert_array_equal(first_terminated, True)
    np.testing.assert_array_equal(first_truncated, True)


@pytest.mark.parametrize("trainer", _TRAINERS)
def test_provider_passes_render_init_kwargs_to_registry(monkeypatch, trainer):
    pytest.importorskip("skrl")
    backend = trainer.split(".")[1]
    if backend == "jax":
        pytest.importorskip("jax")
    module = importlib.import_module(f"motrix_rl_skrl.{backend}.train.ppo")
    recording = RenderConfig(
        headless=True,
        record=RecordConfig(width=640, height=480, path=Path("video.mp4"), fps=30, num_frames=60),
    )
    instance = SimpleNamespace(
        _env_name="cartpole",
        _sim="test-sim",
        _context=SimpleNamespace(run=None, sim_device=None, seed=7),
        _render=recording,
    )
    make = Mock()
    monkeypatch.setattr("motrix_rl_skrl.ppo.env_registry.make", make)

    result = module.Trainer._make_env(instance, 2, mode="play")

    make.assert_called_once_with(
        "cartpole",
        num_envs=2,
        mode="play",
        sim="test-sim",
        sim_device=None,
        seed=7,
        headless=True,
        record=recording.record,
    )
    assert result is make.return_value
