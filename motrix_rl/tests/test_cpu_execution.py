# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import os

import pytest

from motrix_rl.cpu_scheduling import CpuPlacement
from motrix_rl.worker import _cpu_role_environment


def test_role_is_scoped_to_spawn_and_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOTRIX_CPU_PLACEMENT_ROLE", raising=False)
    with _cpu_role_environment("collector"):
        assert os.environ["MOTRIX_CPU_PLACEMENT_ROLE"] == "collector"
    assert "MOTRIX_CPU_PLACEMENT_ROLE" not in os.environ
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT_ROLE", "parent")
    with pytest.raises(ValueError):
        with _cpu_role_environment(None):
            assert "MOTRIX_CPU_PLACEMENT_ROLE" not in os.environ
            raise ValueError("spawn failed")
    assert os.environ["MOTRIX_CPU_PLACEMENT_ROLE"] == "parent"


def test_configured_parent_cannot_leak_policy_into_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    from motrix_rl import cpu_scheduling

    monkeypatch.setattr(
        cpu_scheduling,
        "get_configured_placement",
        lambda: CpuPlacement(primary=0, workers=(1,), allowed=(0, 1)),
    )
    with pytest.raises(RuntimeError, match="fresh training process"):
        with _cpu_role_environment(None):
            raise AssertionError("must reject before spawn")


def test_primary_stays_pinned_until_sampling_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    from motrix_rl import cpu_scheduling

    mask = {0, 1, 2}

    def set_mask(pid, cpus):
        mask.clear()
        mask.update(cpus)

    monkeypatch.setattr(cpu_scheduling.os, "sched_getaffinity", lambda pid: mask.copy())
    monkeypatch.setattr(cpu_scheduling.os, "sched_setaffinity", set_mask)
    monkeypatch.setattr(cpu_scheduling, "validate_gnu_runtime", lambda path: None)
    # This unit test covers affinity ownership, not native compiler loading.
    from contextlib import nullcontext

    import torch

    monkeypatch.setattr(torch.compiler, "set_stance", lambda stance: nullcontext())
    placement = CpuPlacement(primary=0, workers=(1, 2), allowed=(0, 1, 2))
    with pytest.raises(ValueError):
        with cpu_scheduling.pinned_primary(placement):
            assert mask == {0}
            assert mask == {0}  # between sampling calls, not restored per step
            raise ValueError("sampling failed")
    assert mask == {0, 1, 2}


def test_collector_lifecycle_activates_once_after_initial_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import contextmanager

    from motrix_rl import cpu_scheduling

    events = []
    placement = CpuPlacement(primary=0, workers=(1,), allowed=(0, 1))

    @contextmanager
    def pin(value):
        assert value is placement
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    monkeypatch.setattr(cpu_scheduling, "get_configured_placement", lambda: placement)
    monkeypatch.setattr(cpu_scheduling, "pinned_primary", pin)
    scheduling = cpu_scheduling.CollectorCpuScheduling()
    assert events == []
    scheduling.sampling_initialized()
    scheduling.sampling_initialized()
    assert events == ["enter"]
    scheduling.close()
    scheduling.close()
    assert events == ["enter", "exit"]


@pytest.mark.parametrize("fail", [False, True])
def test_worker_runtime_owns_sampling_session(monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    from motrix_rl import cpu_scheduling
    from motrix_rl.worker import Worker, WorkerPlacement, WorkerRuntime, _run_worker

    events = []

    class Session:
        def sampling_initialized(self):
            events.append("ready")

        def close(self):
            events.append("closed")

    class Task(Worker):
        def run(self):
            self.sampling_initialized()
            if fail:
                raise ValueError("task failed")

    monkeypatch.setattr(cpu_scheduling, "CollectorCpuScheduling", Session)
    monkeypatch.setattr("motrix_rl.worker.apply_binding", lambda *args: None)
    task = Task()
    if fail:
        with pytest.raises(ValueError, match="task failed"):
            _run_worker(task, WorkerPlacement(), "collector", WorkerRuntime(cpu_placement_role="collector"))
    else:
        _run_worker(task, WorkerPlacement(), "collector", WorkerRuntime(cpu_placement_role="collector"))
    assert events == ["ready", "closed"]
    assert task._sampling_session is None
