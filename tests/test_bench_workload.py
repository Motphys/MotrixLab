# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from motrixlab.benchmark import workload
from motrixlab.benchmark.env import EnvStepConfig


def test_benchmark_modules_import_without_runtime():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import motrixlab.commands.bench; import motrixlab.benchmark.runner; "
            "import motrixlab.benchmark.workload; "
            "assert not {'numpy', 'torch', 'motrixsim'} & sys.modules.keys()",
        ],
        check=True,
    )


@pytest.mark.parametrize("policy", ["PASSIVE", "ACTIVE"])
def test_load_runtime_preserves_explicit_wait_policy(monkeypatch, policy: str) -> None:
    monkeypatch.setenv("OMP_WAIT_POLICY", policy)
    monkeypatch.delenv("GOMP_SPINCOUNT", raising=False)

    workload.load_runtime()

    assert os.environ["OMP_WAIT_POLICY"] == policy
    assert "GOMP_SPINCOUNT" not in os.environ


def test_load_runtime_preserves_explicit_spin_budget(monkeypatch) -> None:
    monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
    monkeypatch.setenv("GOMP_SPINCOUNT", "0")

    workload.load_runtime()

    assert os.environ["GOMP_SPINCOUNT"] == "0"


def test_prepare_case_builds_standard_case_and_closes_environment(monkeypatch):
    space = SimpleNamespace(
        shape=(2,),
        dtype=np.dtype("float32"),
        low=np.array([-1.0, -1.0], dtype=np.float32),
        high=np.array([1.0, 1.0], dtype=np.float32),
    )
    reference = SimpleNamespace(
        action_space=space,
        num_envs=3,
        device=torch.device("cpu"),
        device_context=lambda: torch.device("cpu"),
        step=Mock(),
        close=Mock(),
    )

    def make(name, *, mode, num_envs, seed, sim=None):
        assert (name, mode, num_envs, seed, sim) == ("reference", "train", 3, 123, "test-backend")
        return reference

    registry = SimpleNamespace(make=make)
    monkeypatch.setattr(workload, "load_runtime", lambda: (torch, registry))
    config = EnvStepConfig(steps=2, warmup=0, env_name="reference", num_envs=(3,), seed=123, sim_backend="test-backend")
    with torch.device("meta"):
        env, case = workload.prepare_case(config, 3)
        with case:
            assert env is reference
            assert case.items_per_step == 3
            case.step()
            assert torch.empty(0).device == reference.device
        assert torch.empty(0).device.type == "meta"
    reference.step.assert_called_once()
    (actions,) = reference.step.call_args.args
    assert actions.shape == (3, 2)
    assert actions.dtype == torch.float32
    assert ((actions >= -1.0) & (actions <= 1.0)).all()
    reference.close.assert_called_once()


@pytest.mark.parametrize("zero_actions", [False, True])
def test_prepare_case_seeds_environment_randomness(monkeypatch, zero_actions: bool) -> None:
    from motrix_rl import cpu_scheduling

    monkeypatch.setattr(cpu_scheduling, "get_configured_placement", lambda: None)
    space = SimpleNamespace(shape=(2,), low=np.full(2, -1.0), high=np.full(2, 1.0))
    samples = []

    def make(name, *, mode, num_envs, seed, sim):
        samples.append((seed, torch.rand(4)))
        return SimpleNamespace(
            action_space=space,
            device=torch.device("cpu"),
            device_context=lambda: torch.device("cpu"),
            num_envs=num_envs,
            step=lambda actions: samples.append(torch.rand(4)),
        )

    monkeypatch.setattr(workload, "load_runtime", lambda: (torch, SimpleNamespace(make=make)))
    config = EnvStepConfig(steps=1, warmup=0, env_name="reference", num_envs=(3,), seed=123, zero_actions=zero_actions)
    expected = []
    for _ in range(2):
        torch.rand(17)  # External consumers must not affect the next case's seed.
        _, case = workload.prepare_case(config, 3)
        case.step()
        expected.append(samples[-2:])
        case.close_once()
    assert expected[0][0][0] == expected[1][0][0] == 123
    torch.testing.assert_close(expected[0][0][1], expected[1][0][1], rtol=0, atol=0)
    torch.testing.assert_close(expected[0][1], expected[1][1], rtol=0, atol=0)


def test_prepare_case_rejects_env_that_changes_requested_batch(monkeypatch):
    space = SimpleNamespace(
        shape=(2,),
        dtype=np.dtype("float32"),
        low=np.array([-1.0, -1.0], dtype=np.float32),
        high=np.array([1.0, 1.0], dtype=np.float32),
    )
    clamped = SimpleNamespace(device_context=nullcontext, action_space=space, num_envs=2, step=Mock(), close=Mock())
    registry = SimpleNamespace(make=lambda *args, **kwargs: clamped)
    monkeypatch.setattr(workload, "load_runtime", lambda: (torch, registry))
    config = EnvStepConfig(steps=2, warmup=0, env_name="reference", num_envs=(3,))
    try:
        workload.prepare_case(config, 3)
    except ValueError as error:
        assert "requested 3" in str(error)
    else:
        raise AssertionError("expected ValueError")
    clamped.close.assert_called_once()
