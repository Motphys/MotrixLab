# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from motrixlab.benchmark import env as env_benchmark
from motrixlab.commands import bench

from motrix_bench import SCHEMA_VERSION, BenchmarkResult, PreparedCase


@pytest.fixture
def benchmark():
    return bench


def _result(**overrides):
    keywords: dict = {
        "benchmark": "env.step",
        "label": "cartpole (num_envs=2048)",
        "steps": 1000,
        "warmup": 10,
        "elapsed_seconds": 1.0,
        "samples_ms": (1.0, 1.0, 1.0),
        "p10_ms": 1.0,
        "median_ms": 1.0,
        "p90_ms": 1.0,
        "items_per_step": 2048.0,
        "sustained_items_per_second": 2048000.0,
        "equivalent_items_per_second": 2048000.0,
    }
    keywords.update(overrides)
    return BenchmarkResult(SCHEMA_VERSION, **keywords)


def test_named_dispatch_renders_env_step_results(benchmark, monkeypatch, capsys):
    run_calls = []

    def run(config):
        run_calls.append(config)
        return [_result()]

    monkeypatch.setattr(env_benchmark, "run", run)
    monkeypatch.setattr(sys, "argv", ["mxlab bench", "env.step", "--env", "cartpole"])
    assert benchmark.main() == 0
    out = capsys.readouterr().out
    assert "env.step" in out
    assert "cartpole (num_envs=2048)" in out
    assert run_calls[0].env_name == "cartpole"
    assert run_calls[0].num_envs == (2048,)
    assert run_calls[0].steps == 1000
    assert run_calls[0].warmup == 10


def test_named_dispatch_env_step_json(benchmark, monkeypatch, capfd):
    def run(config):
        print("Python diagnostic")
        os.write(1, b"native diagnostic\n")
        return [_result()]

    monkeypatch.setattr(env_benchmark, "run", run)
    monkeypatch.setattr(sys, "argv", ["mxlab bench", "env.step", "--env", "cartpole", "--json"])
    assert benchmark.main() == 0
    out, err = capfd.readouterr()
    (result,) = map(json.loads, out.splitlines())
    assert result["benchmark"] == "env.step"
    assert result["label"] == "cartpole (num_envs=2048)"
    assert "Python diagnostic" in err
    assert "native diagnostic" in err


def test_env_step_runs_each_requested_batch(monkeypatch):
    configs = []

    def fake_prepare_case(config, num_envs):
        configs.append(num_envs)
        return SimpleNamespace(perf=Mock()), PreparedCase(
            step=lambda: None,
            items_per_step=float(num_envs),
        )

    monkeypatch.setattr(
        "motrixlab.benchmark.workload.prepare_case",
        fake_prepare_case,
    )
    config = env_benchmark.EnvStepConfig(steps=3, warmup=1, env_name="cartpole", num_envs=(4, 8), zero_actions=True)
    results = env_benchmark.run(config)
    assert configs == [4, 8]
    assert [result.items_per_step for result in results] == [4.0, 8.0]
    assert [result.label for result in results] == ["cartpole (num_envs=4)", "cartpole (num_envs=8)"]


def test_breakdown_warms_separately_and_excludes_warmup_from_profile(monkeypatch, capsys) -> None:
    from motrix_env_core.perf import Perf

    perf = Perf()
    observed = []
    calls = []
    closed = Mock()

    def step():
        calls.append(len(calls) + 1)
        with perf.scope("step"):
            if perf.enabled:
                observed.append(calls[-1])

    events = []
    profile_case = PreparedCase(
        step=step,
        close=closed,
        before_step=lambda: events.append(("before", len(calls))),
        synchronize=lambda: events.append(("sync", len(calls))),
    )
    monkeypatch.setattr(env_benchmark, "prepare", lambda config: PreparedCase(step=lambda: None))
    monkeypatch.setattr(
        env_benchmark.workload,
        "prepare_case",
        lambda config, n: (SimpleNamespace(perf=perf, device=torch.device("cuda:1")), profile_case),
    )
    monkeypatch.setattr(env_benchmark.runner, "print_profile_tree", lambda root: None)
    config = env_benchmark.EnvStepConfig(steps=3, warmup=2, env_name="reference", num_envs=(4,), breakdown=True)
    env_benchmark.run(config)
    assert calls == [1, 2, 3, 4, 5]
    assert observed == [3, 4, 5]
    assert events == [("before", 0), ("sync", 1), ("before", 1), ("sync", 2), ("sync", 3), ("sync", 4), ("sync", 5)]
    assert "Post-step CUDA waits" in capsys.readouterr().err
    assert perf.snapshot()[0].count == 3
    closed.assert_called_once()


@pytest.mark.parametrize("phase", ["before", "step", "sync"])
def test_breakdown_closes_case_when_warmup_fails(monkeypatch, phase: str) -> None:
    closed = Mock()

    def fail():
        raise RuntimeError("warmup failed")

    profile_case = PreparedCase(
        step=fail if phase == "step" else lambda: None,
        before_step=fail if phase == "before" else None,
        synchronize=fail if phase == "sync" else None,
        close=closed,
    )
    monkeypatch.setattr(env_benchmark, "prepare", lambda config: PreparedCase(step=lambda: None))
    monkeypatch.setattr(
        env_benchmark.workload, "prepare_case", lambda config, n: (SimpleNamespace(perf=Mock()), profile_case)
    )
    config = env_benchmark.EnvStepConfig(steps=3, warmup=2, env_name="reference", num_envs=(4,), breakdown=True)
    with pytest.raises(RuntimeError, match="warmup failed"):
        env_benchmark.run(config)
    closed.assert_called_once()


@pytest.mark.parametrize("requested, forwarded", [("auto", "auto"), ("default", "default"), ("topology", "topology")])
def test_public_prepare_applies_requested_cpu_placement_before_environment(monkeypatch, requested, forwarded):
    from motrix_rl import cpu_scheduling

    startup_calls = []
    prepared = PreparedCase(step=lambda: None, items_per_step=4.0)

    def initialize(config):
        startup_calls.append(config.placement)

    def fake_prepare_case(config, num_envs):
        assert startup_calls == [forwarded]
        assert config.cpu_placement == requested
        assert config.num_envs == (4,)
        assert num_envs == 4
        return object(), prepared

    monkeypatch.setattr(cpu_scheduling, "initialize_cpu_scheduling", initialize)
    monkeypatch.setattr(env_benchmark.workload, "prepare_case", fake_prepare_case)
    config = env_benchmark.EnvStepConfig(
        steps=2, warmup=0, env_name="reference", num_envs=(4, 8), cpu_placement=requested
    )
    assert env_benchmark.register().prepare(config) is prepared
    prepared.close_once()


def test_run_uses_public_prepare_startup_without_duplicate_initialization(monkeypatch):
    from motrix_rl import cpu_scheduling

    startup_calls = []
    monkeypatch.setattr(
        cpu_scheduling,
        "initialize_cpu_scheduling",
        lambda config: startup_calls.append(config.placement),
    )
    monkeypatch.setattr(
        env_benchmark.workload,
        "prepare_case",
        lambda config, num_envs: (object(), PreparedCase(step=lambda: None, items_per_step=float(num_envs))),
    )
    config = env_benchmark.EnvStepConfig(
        steps=2, warmup=0, env_name="reference", num_envs=(4,), cpu_placement="topology"
    )
    results = env_benchmark.register().run(config)
    assert len(results) == 1
    assert startup_calls == ["topology"]


def test_public_prepare_propagates_cpu_placement_failure_before_environment(monkeypatch):
    from motrix_rl import cpu_scheduling

    def reject(config):
        raise ValueError("placement conflicts with explicit policy")

    prepare_case = Mock()
    monkeypatch.setattr(cpu_scheduling, "initialize_cpu_scheduling", reject)
    monkeypatch.setattr(env_benchmark.workload, "prepare_case", prepare_case)
    config = env_benchmark.EnvStepConfig(
        steps=2, warmup=0, env_name="reference", num_envs=(4,), cpu_placement="topology"
    )
    with pytest.raises(ValueError, match="placement conflicts"):
        env_benchmark.register().prepare(config)
    prepare_case.assert_not_called()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--steps", "0"],
        ["--steps", "-1"],
        ["--warmup", "-1"],
        ["--num-envs", "0"],
    ],
)
def test_invalid_measurement_options_fail_before_runtime(benchmark, monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", ["mxlab bench", "env.step", "--env", "cartpole", *arguments])
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 2


def test_control_case_times_steps_and_synchronizes_the_simulation_device(monkeypatch):
    from motrixlab.benchmark.workload import prepare_control_case

    from motrix_bench import BenchmarkConfig, run_case

    sync = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    env = SimpleNamespace(device=torch.device("cuda:1"), num_envs=8)
    loop = SimpleNamespace(env=env, step=Mock(), reset=Mock())
    case = prepare_control_case(loop)
    assert not loop.step.called
    result = run_case(case, BenchmarkConfig(steps=2, warmup=1), benchmark="control.step")
    assert result.items_per_step == env.num_envs
    assert loop.step.call_count == 3
    assert [args[0] for args, _ in sync.call_args_list] == [env.device] * 3
