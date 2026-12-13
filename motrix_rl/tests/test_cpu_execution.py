# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import os
from dataclasses import dataclass

import pytest

from motrix_rl.cpu_scheduling import CpuPlacement, CpuSchedulingCfg
from motrix_rl.worker import _cpu_scheduling_environment


def test_scheduling_config_is_scoped_to_spawn_and_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOTRIX_WORKER_CPU_SCHEDULING", raising=False)
    with _cpu_scheduling_environment(CpuSchedulingCfg()):
        assert os.environ["MOTRIX_WORKER_CPU_SCHEDULING"] == "auto"
    assert "MOTRIX_WORKER_CPU_SCHEDULING" not in os.environ
    monkeypatch.setenv("MOTRIX_WORKER_CPU_SCHEDULING", "parent")
    with pytest.raises(ValueError):
        with _cpu_scheduling_environment(None):
            assert "MOTRIX_WORKER_CPU_SCHEDULING" not in os.environ
            raise ValueError("spawn failed")
    assert os.environ["MOTRIX_WORKER_CPU_SCHEDULING"] == "parent"


def test_explicit_runtime_thread_budget_disables_auto_before_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOTRIX_WORKER_CPU_SCHEDULING", raising=False)
    with _cpu_scheduling_environment(CpuSchedulingCfg("auto"), 4):
        assert os.environ["MOTRIX_WORKER_CPU_SCHEDULING"] == "default"
    assert "MOTRIX_WORKER_CPU_SCHEDULING" not in os.environ
    with pytest.raises(ValueError, match="explicit Torch thread budget"):
        with _cpu_scheduling_environment(CpuSchedulingCfg("topology"), 4):
            pytest.fail("conflict must be rejected before spawn")


def test_configured_parent_cannot_leak_policy_into_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    from motrix_rl import cpu_scheduling

    monkeypatch.setattr(
        cpu_scheduling,
        "get_configured_placement",
        lambda: CpuPlacement(primary=0, workers=(1,), allowed=(0, 1)),
    )
    with pytest.raises(RuntimeError, match="fresh training process"):
        with _cpu_scheduling_environment(None):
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
    scheduling = cpu_scheduling.CpuSchedulingSession(placement)
    scheduling.activate()
    scheduling.activate()
    scheduling.close()
    assert events == ["enter", "exit"]


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("close_scope", [False, True])
def test_worker_runtime_owns_sampling_session(
    monkeypatch: pytest.MonkeyPatch, fail: bool, scheduled: bool, close_scope: bool
) -> None:
    from contextlib import ExitStack, contextmanager, nullcontext

    from motrix_rl import cpu_scheduling
    from motrix_rl.worker import Worker, WorkerContext, WorkerPlacement, WorkerRuntime, _run_worker

    events = []
    abandoned_scopes = []
    placement = CpuPlacement(0, (), (0,))

    @contextmanager
    def pin(value):
        assert value is placement
        events.append("ready")
        try:
            yield
        finally:
            events.append("closed")

    @dataclass(frozen=True)
    class Task(Worker):
        def run(self, context: WorkerContext) -> None:
            events.append("run")
            scope = ExitStack()
            if not close_scope:
                abandoned_scopes.append(scope)
            try:
                # An abandoned scope exercises the framework's finally backstop.
                with scope if close_scope else nullcontext():
                    events.append("first_sample")
                    scope.enter_context(context.cpu_affinity())
                    events.append("sampling")
                    if fail:
                        raise ValueError("task failed")
            finally:
                events.append("cleanup")

    monkeypatch.setattr(cpu_scheduling, "pinned_primary", pin)
    monkeypatch.setattr(cpu_scheduling, "get_configured_placement", lambda: placement)
    monkeypatch.setattr("motrix_rl.worker.apply_binding", lambda *args: None)
    task = Task()
    runtime = WorkerRuntime(cpu_scheduling=CpuSchedulingCfg() if scheduled else None)
    if fail:
        with pytest.raises(ValueError, match="task failed"):
            _run_worker(task, WorkerPlacement(), "collector", runtime)
    else:
        _run_worker(task, WorkerPlacement(), "collector", runtime)
    if scheduled:
        assert events == (
            ["run", "first_sample", "ready", "sampling", "closed", "cleanup"]
            if close_scope
            else ["run", "first_sample", "ready", "sampling", "cleanup", "closed"]
        )
    else:
        assert events == ["run", "first_sample", "sampling", "cleanup"]
    # Direct calls explicitly opt out of scheduling, independent of prior runs.
    events.clear()
    if fail:
        with pytest.raises(ValueError, match="task failed"):
            task.run(WorkerContext())
    else:
        task.run(WorkerContext())
    assert events == ["run", "first_sample", "sampling", "cleanup"]
    for scope in abandoned_scopes:
        scope.close()
