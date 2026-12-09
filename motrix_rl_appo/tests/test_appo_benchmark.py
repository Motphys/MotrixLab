# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import argparse
from contextlib import nullcontext

import gymnasium as gym
import numpy as np
import pytest
import torch

from motrix_bench import PreparedCase
from motrix_env_core import registry
from motrix_env_core.array import env as array_env
from motrix_env_core.array.env import ArrayEnvState, EnvObs, FinalObs
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_rl_appo import benchmark


def _config(*options: str) -> benchmark.AppoCollectorConfig:
    parser = argparse.ArgumentParser()
    benchmark.configure(parser)
    return benchmark.build_config(parser.parse_args(["--env", "fake", *options]))


@pytest.mark.parametrize(
    "options",
    [
        ("--steps", "0"),
        ("--warmup", "-1"),
        ("--num-envs", "0"),
        ("--rollout-steps", "0"),
        ("--device", "mps"),
        ("--device", "cuda:-1"),
        ("--storage-device", "cpu:1"),
    ],
)
def test_cli_config_rejects_invalid_options(options: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        _config(*options)


def test_direct_config_requires_batch_sizes() -> None:
    with pytest.raises(ValueError, match="batch sizes"):
        benchmark.AppoCollectorConfig(steps=1, env_name="fake", num_envs=())


def test_run_sweeps_batches_and_reports_chunk_units(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared: list[benchmark.AppoCollectorConfig] = []
    calls: list[int] = []
    closed: list[int] = []

    def prepare(config: benchmark.AppoCollectorConfig) -> PreparedCase:
        prepared.append(config)
        count = config.num_envs[0]
        return PreparedCase(
            step=lambda: calls.append(count),
            close=lambda: closed.append(count),
            items_per_step=float(count * config.rollout_steps),
            unit="transitions",
        )

    monkeypatch.setattr(benchmark, "prepare", prepare)
    spec = benchmark.register()
    config = _config("--num-envs", "2", "3", "--steps", "2", "--warmup", "1", "--device", "cuda:0")
    results = spec.run(config)
    assert spec.name == "appo.collector.step"
    assert [cfg.num_envs for cfg in prepared] == [(2,), (3,)]
    assert all(cfg.storage_device == config.device for cfg in prepared)
    assert calls == [2] * 3 + [3] * 3
    assert closed == [2, 3]
    assert [result.items_per_step for result in results] == [2 * config.rollout_steps, 3 * config.rollout_steps]
    assert all(result.unit == "transitions" and result.steps == 2 for result in results)
    assert results[0].metadata["sample_unit"] == "rollout chunk"
    assert results[0].metadata["policy"] == "random untrained policy"
    assert "learner" in results[0].metadata["excluded"]
    assert results[0].metadata["effective_appo_config"]["rollout_steps"] == config.rollout_steps


class FakeEnv:
    """Small borrowed-buffer env, with a timeout to exercise the real critic."""

    device_context = staticmethod(nullcontext)

    num_envs = 2
    action_space = gym.spaces.Box(-1, 1, (1,), dtype=np.float32)
    observation_spec = ObservationSpec(
        {"policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (2,), dtype=np.float32))}
    )

    def __init__(self) -> None:
        self.obs = torch.zeros(2, 2)
        self.steps = 0
        self.initializations = 0
        self.closes = 0
        self.fail = False
        self.state: ArrayEnvState

    def initialize(self) -> ArrayEnvState:
        self.initializations += 1
        self.state = self._state()
        return self.state

    def _state(self) -> ArrayEnvState:
        return ArrayEnvState(
            EnvObs({"policy": self.obs}),
            torch.ones(2),
            torch.zeros(2, dtype=torch.bool),
            torch.tensor([True, False]),
            torch.zeros(2, dtype=torch.long),
            final_obs=FinalObs(torch.tensor([0]), EnvObs({"policy": self.obs[:1].clone()})),
        )

    def step(self, actions: torch.Tensor) -> ArrayEnvState:
        if self.fail:
            raise RuntimeError("step failed")
        assert actions.shape == (2, 1)
        assert torch.isfinite(actions).all()
        self.steps += 1
        self.obs.add_(1)
        self.state = self._state()
        return self.state

    def close(self) -> None:
        self.closes += 1


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch) -> FakeEnv:
    env = FakeEnv()
    # Replace the frontend type check together with the registry boundary. The
    # workload itself still uses real networks, metrics and ChunkCollector.
    monkeypatch.setattr(array_env, "ArrayEnv", FakeEnv)
    monkeypatch.setattr(registry, "make", lambda *args, **kwargs: env)
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT", "default")
    return env


def test_prepare_collects_real_chunks_and_closes_once(fake_env: FakeEnv) -> None:
    config = _config("--num-envs", "2", "--steps", "2", "--warmup", "1", "--rollout-steps", "3")
    case = benchmark.prepare(config)
    assert fake_env.initializations == 1
    chunk, returns, lengths, _, _ = case.step()
    assert fake_env.steps == 3
    assert chunk["obs"].shape == (2, 3, 2)
    assert all(value.device.type == "cpu" for value in chunk.values())
    torch.testing.assert_close(chunk["obs"][0, :, 0], torch.arange(3, dtype=torch.float32))
    assert returns == [1.0] * 3 and lengths == [1] * 3
    case.step()
    assert fake_env.steps == 6
    assert case.items_per_step == 6
    case.close_once()
    case.close_once()
    assert fake_env.closes == 1


def test_topology_initializes_rollout_before_activating_affinity(
    fake_env: FakeEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    from motrix_rl import cpu_scheduling

    class Scheduling:
        enabled = True

        def __init__(self, placement: None) -> None:
            self.active = False

        def activate(self) -> None:
            self.active = True

        def close(self) -> None:
            self.active = False

    scheduling = Scheduling(None)
    monkeypatch.setattr(cpu_scheduling, "initialize_cpu_scheduling", lambda config: None)
    monkeypatch.setattr(cpu_scheduling, "CpuSchedulingSession", lambda placement: scheduling)
    active_during_step: list[bool] = []
    original_step = fake_env.step

    def step(actions: torch.Tensor) -> ArrayEnvState:
        active_during_step.append(scheduling.active)
        return original_step(actions)

    monkeypatch.setattr(fake_env, "step", step)
    config = _config("--num-envs", "2", "--steps", "2", "--warmup", "0", "--rollout-steps", "3")
    results = benchmark.run(config)
    # One complete setup chunk initializes lazy environment execution while
    # affinity is wide; only the requested chunks run with placement active.
    assert active_during_step == [False] * 3 + [True] * 6
    assert results[0].steps == 2
    assert not scheduling.active
    assert fake_env.closes == 1


def test_failed_measurement_closes_environment(fake_env: FakeEnv) -> None:
    fake_env.fail = True
    config = _config("--num-envs", "2", "--steps", "1", "--warmup", "0", "--rollout-steps", "1")
    with pytest.raises(RuntimeError, match="step failed"):
        benchmark.run(config)
    assert fake_env.closes == 1


def test_failed_preparation_closes_environment(fake_env: FakeEnv) -> None:
    config = _config("--num-envs", "3", "--steps", "1")
    with pytest.raises(ValueError, match="requested 3"):
        benchmark.prepare(config)
    assert fake_env.closes == 1
