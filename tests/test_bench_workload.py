# Copyright Motphys Technology Co., Ltd. 2025, 2026

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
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


def test_prepare_case_builds_standard_case_and_closes_environment(monkeypatch):
    space = SimpleNamespace(
        shape=(2,),
        dtype=np.dtype("float32"),
        low=np.array([-1.0, -1.0], dtype=np.float32),
        high=np.array([1.0, 1.0], dtype=np.float32),
    )
    reference = SimpleNamespace(action_space=space, num_envs=3, device=torch.device("cpu"), step=Mock(), close=Mock())

    def make(name, *, mode, num_envs, seed, sim=None, sim_device=None):
        assert (name, mode, num_envs, seed, sim) == ("reference", "train", 3, 123, "test-backend")
        return reference

    registry = SimpleNamespace(make=make)
    monkeypatch.setattr(workload, "load_runtime", lambda: (torch, registry))
    config = EnvStepConfig(steps=2, warmup=0, env_name="reference", num_envs=(3,), seed=123, sim_backend="test-backend")
    env, case = workload.prepare_case(config, 3)
    assert env is reference
    assert case.items_per_step == 3
    case.step()
    reference.step.assert_called_once()
    (actions,) = reference.step.call_args.args
    assert actions.shape == (3, 2)
    assert actions.dtype == torch.float32
    assert ((actions >= -1.0) & (actions <= 1.0)).all()
    case.close_once()
    reference.close.assert_called_once()


def test_prepare_case_rejects_env_that_changes_requested_batch(monkeypatch):
    space = SimpleNamespace(
        shape=(2,),
        dtype=np.dtype("float32"),
        low=np.array([-1.0, -1.0], dtype=np.float32),
        high=np.array([1.0, 1.0], dtype=np.float32),
    )
    clamped = SimpleNamespace(action_space=space, num_envs=2, step=Mock(), close=Mock())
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
