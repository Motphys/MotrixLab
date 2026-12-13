# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Tests for the generic process-backed worker abstraction."""

import multiprocessing as mp
import os
import random
from dataclasses import dataclass
from multiprocessing.queues import Queue

import numpy as np
import pytest

from motrix_rl.worker import Worker, WorkerContext, WorkerError, WorkerHandle, WorkerPlacement, WorkerRuntime


@dataclass
class _WorkerConfig:
    value: int


class _ExampleWorker(Worker):
    def __init__(self, result_queue, config: _WorkerConfig) -> None:
        self.result_queue = result_queue
        self.config = config

    def run(self, context: WorkerContext) -> None:
        self.result_queue.put(self.config.value)


class _SlottedWorker(Worker):
    __slots__ = ("result_queue", "value")

    def __init__(self, result_queue, value: int) -> None:
        self.result_queue = result_queue
        self.value = value

    def run(self, context: WorkerContext) -> None:
        self.result_queue.put(self.value)


@dataclass(frozen=True)
class _FrozenWorker(Worker):
    result_queue: Queue
    value: int

    def run(self, context: WorkerContext) -> None:
        context.sampling_initialized()
        self.result_queue.put(self.value)
        context.sampling_finished()


@pytest.mark.integration
def test_frozen_worker_spawn_preserves_state() -> None:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    task = _FrozenWorker(result_queue, 42)
    handle = task.start(ctx, name="frozen-worker")
    try:
        handle.join(timeout=10)
        handle.check()
        assert handle.exitcode == 0
        assert result_queue.get(timeout=2) == task.value
    finally:
        if handle.is_alive:
            handle.terminate()
            handle.join(timeout=5)
        handle.close()
        result_queue.close()
        result_queue.join_thread()


class _RuntimeProbe(Worker):
    def __init__(self, results) -> None:
        self.results = results

    def run(self, context: WorkerContext) -> None:
        import torch

        self.results.put(
            (
                torch.get_num_threads(),
                torch.initial_seed(),
                torch.rand(4).tolist(),
                [random.random() for _ in range(4)],
                np.random.random(4).tolist(),
            )
        )


@pytest.mark.integration
@pytest.mark.parametrize("seed", [0, 23, 2**40 + 23])
def test_worker_runtime_is_applied_before_task_and_does_not_change_parent(seed: int) -> None:
    import torch

    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    parent_threads = torch.get_num_threads()
    parent_rng = torch.get_rng_state().clone()
    parent_python_rng = random.getstate()
    parent_numpy_rng = np.random.get_state()
    handles = []
    try:
        for _ in range(2):
            handles.append(_RuntimeProbe(results).start(ctx, runtime=WorkerRuntime(torch_num_threads=1, seed=seed)))
        observed = [results.get(timeout=20) for _ in handles]
        for handle in handles:
            handle.join(timeout=10)
            assert handle.exitcode == 0
        assert observed[0] == observed[1]
        assert observed[0][:2] == (1, seed)
        expected = torch.rand(4, generator=torch.Generator().manual_seed(seed)).tolist()
        assert observed[0][2] == expected
        python_rng = random.Random(seed)
        assert observed[0][3] == [python_rng.random() for _ in range(4)]
        assert observed[0][4] == np.random.RandomState(seed % (2**32)).random(4).tolist()
        assert torch.get_num_threads() == parent_threads
        assert torch.equal(torch.get_rng_state(), parent_rng)
        assert random.getstate() == parent_python_rng
        numpy_rng = np.random.get_state()
        assert numpy_rng[0] == parent_numpy_rng[0]
        np.testing.assert_array_equal(numpy_rng[1], parent_numpy_rng[1])
        assert numpy_rng[2:] == parent_numpy_rng[2:]
    finally:
        for handle in handles:
            if handle.is_alive:
                handle.terminate()
                handle.join(timeout=5)
            handle.close()
        results.close()
        results.join_thread()


def test_worker_runtime_rejects_nonpositive_thread_budget() -> None:
    with pytest.raises(ValueError, match="positive"):
        WorkerRuntime(torch_num_threads=0)


def test_worker_start_returns_parent_handle() -> None:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    available_cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    cpus = tuple(available_cpus[:2])
    worker = _ExampleWorker(result_queue, _WorkerConfig(42))

    handle = worker.start(ctx, name="example-worker", placement=WorkerPlacement(cpus=cpus))

    assert isinstance(handle, WorkerHandle)
    assert handle.pid is not None
    handle.join(timeout=10)

    assert handle.exitcode == 0
    assert not handle.is_alive
    assert result_queue.get(timeout=2) == 42
    assert handle.placement.cpus == cpus


def test_slotted_worker_spawn_preserves_state() -> None:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    handle = _SlottedWorker(result_queue, 42).start(ctx, name="slotted-worker")

    handle.join(timeout=10)

    assert handle.exitcode == 0
    assert result_queue.get(timeout=2) == 42


class _NoisyWorker(Worker):
    """Write through every layer that could reach a parent-owned terminal."""

    def __init__(self, log_path, done) -> None:
        self.log_path = log_path
        self.done = done

    def run(self, context: WorkerContext) -> None:
        import logging
        import os
        import sys

        print("python stdout line")
        sys.stderr.write("python stderr line\n")
        os.write(1, b"native fd1 line\n")
        logging.getLogger("noisy").info("logging line")
        self.done.put(str(self.log_path.read_text()))


def test_worker_log_path_captures_stdio_logging_and_restores_parent(tmp_path) -> None:
    ctx = mp.get_context("fork")
    done = ctx.Queue()
    log_path = tmp_path / "collector.log"
    handle = _NoisyWorker(log_path, done).start(ctx, name="noisy", runtime=WorkerRuntime(log_path=log_path))
    handle.join(timeout=10)
    assert handle.exitcode == 0
    text = done.get(timeout=5)
    assert "python stdout line" in text
    assert "python stderr line" in text
    assert "native fd1 line" in text
    assert "logging line" in text
    # The parent's fds must be back on the captured pipes after start().
    assert os.dup2(1, 1) == 1


def test_worker_without_log_path_keeps_default_stdio(tmp_path) -> None:
    ctx = mp.get_context("fork")
    done = ctx.Queue()

    class _QuietWorker(Worker):
        def __init__(self, done) -> None:
            self.done = done

        def run(self, context: WorkerContext) -> None:
            self.done.put(True)

    handle = _QuietWorker(done).start(ctx, name="quiet", runtime=WorkerRuntime())
    handle.join(timeout=10)
    assert handle.exitcode == 0 and done.get(timeout=5) is True


def test_worker_resolves_cpu_spec_before_spawn_and_preserves_explicit_thread_budget(monkeypatch) -> None:
    import torch

    from motrix_rl.worker import WorkerPlacement, _run_worker

    seen = []

    class Task(Worker):
        def run(self, context: WorkerContext) -> None:
            seen.append("run")

    monkeypatch.setattr("motrix_rl.worker.apply_binding", lambda *args: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: seen.append(n))
    _run_worker(Task(), WorkerPlacement(cpus=(2, 4), cpu_spec="2,4"), "test", WorkerRuntime(torch_num_threads=1))
    assert seen == [1, "run"]


class _FailingWorker(Worker):
    def run(self, context: WorkerContext) -> None:
        raise ValueError("large report " + "x" * 100_000 + " failure-tail")


class _NativeExitWorker(Worker):
    def run(self, context: WorkerContext) -> None:
        os._exit(7)


@pytest.mark.integration
@pytest.mark.parametrize("task,expected", [(_FailingWorker, "failure-tail"), (_NativeExitWorker, "code 7")])
def test_worker_failure_is_nonblocking_repeatable_and_bounded(task, expected, tmp_path) -> None:
    handle = task().start(
        mp.get_context("spawn"), name="failing", runtime=WorkerRuntime(log_path=tmp_path / "worker.log")
    )
    try:
        handle.join(timeout=15)
        assert not handle.is_alive  # even a large traceback cannot block the child send
        for _ in range(2):
            with pytest.raises(WorkerError, match=expected):
                handle.check()
        if task is _FailingWorker:
            assert "large report" in (tmp_path / "worker.log").read_text()
    finally:
        if handle.is_alive:
            handle.kill()
            handle.join(5)
        handle.close()
        handle.close()


def test_normal_exit_passes_health_check_and_close_releases_pipe() -> None:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    handle = _ExampleWorker(queue, _WorkerConfig(42)).start(ctx)
    try:
        assert queue.get(timeout=10) == 42
        handle.join(10)
        handle.check()
    finally:
        if handle.is_alive:
            handle.terminate()
            handle.join(5)
        handle.close()
        handle.close()
        queue.close()
