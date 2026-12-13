# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Small process-backed worker abstraction.

``Worker`` contains only the task executed in the child process. ``WorkerHandle``
contains the parent-side process lifecycle and placement state returned by
:meth:`Worker.start`.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from motrix_rl.cpu_scheduling import CpuSchedulingSession

from motrix_rl.cpu_scheduling import CpuResourceConstraints, CpuSchedulingCfg, resolve_cpu_resources
from motrix_rl.log.process_logging import configure_process_logging, inherit_log_stdio
from motrix_rl.numa import apply_binding, spawn_placement


@dataclass(frozen=True)
class WorkerContext:
    """Borrowed child runtime; the framework owns its sampling session.

    Direct calls use an empty context. Affinity scopes then leave CPU placement
    untouched, just like workers started without CPU scheduling.
    """

    _sampling_session: CpuSchedulingSession | None = None

    @contextmanager
    def cpu_affinity(self) -> Iterator[None]:
        """Pin the calling thread to the configured primary CPU, then restore it.

        OpenMP helpers retain their startup placement; this only binds the caller.
        Enter after the first successful sample if it must run with wide affinity.
        Leave this scope before cleaning up algorithm-owned environments/resources.
        """
        try:
            if self._sampling_session is not None:
                self._sampling_session.activate()
            yield
        finally:
            if self._sampling_session is not None:
                self._sampling_session.close()


@dataclass(frozen=True)
class WorkerRuntime:
    """Optional child initialization, applied before the task runs.

    The caller owns seed derivation and thread budgets. ``seed`` initializes
    Python, NumPy and Torch default RNGs; NumPy uses its low 32 bits.
    ``log_path`` routes the child's logging and fd 1/2 to a file so its output
    cannot corrupt a parent-owned console; the parent also holds the file on
    fd 1/2 across spawn so import-time output is captured too. Unset values
    leave process defaults untouched.
    """

    torch_num_threads: int | None = None
    seed: int | None = None
    log_path: Path | None = None
    cpu_scheduling: CpuSchedulingCfg | None = None

    def __post_init__(self) -> None:
        if self.torch_num_threads is not None and self.torch_num_threads < 1:
            raise ValueError("torch_num_threads must be positive")


@dataclass(frozen=True)
class WorkerPlacement:
    """CPU and NUMA placement requested for a worker process."""

    numa_node: int | None = None
    cpus: tuple[int, ...] = ()
    cpu_spec: str | None = None


class WorkerError(RuntimeError):
    """A child reported an exception or exited unsuccessfully."""


class WorkerHandle:
    """Parent-side lifecycle handle for a started worker."""

    def __init__(self, process: mp.Process, *, name: str, placement: WorkerPlacement, errors: Connection) -> None:
        self._errors = errors
        self._failure: str | None = None
        self._closed = False
        self._process = process
        self.name = name
        self.placement = placement

    def check(self) -> None:
        """Nonblocking health check; normal exit is not an error.

        Error summaries are cached, so repeated checks preserve the failure.
        Bootstrap/import/native failures without a report fall back to exitcode.
        """
        if self._closed:
            raise RuntimeError(f"Worker {self.name!r} handle is closed")
        if self._failure is None and self._errors.poll():
            try:
                self._failure = self._errors.recv_bytes().decode("utf-8", errors="replace")
            except EOFError:
                pass
        if self._failure is not None:
            raise WorkerError(f"Worker {self.name!r} failed:\n{self._failure}")
        if self.exitcode not in (None, 0):
            raise WorkerError(f"Worker {self.name!r} exited with code {self.exitcode}")

    def close(self) -> None:
        """Release process/error resources after exit; does not stop a live task."""
        if self._closed:
            return
        self._process.close()
        self._errors.close()
        self._closed = True

    def join(self, timeout: float | None = None) -> None:
        """Wait for the child process to exit."""
        self._process.join(timeout)

    def terminate(self) -> None:
        """Request graceful operating-system termination."""
        self._process.terminate()

    def kill(self) -> None:
        """Forcefully kill the child process."""
        self._process.kill()

    @property
    def process(self) -> mp.Process:
        """Return the underlying parent-side process object."""
        return self._process

    @property
    def pid(self) -> int | None:
        """Return the child PID."""
        return self._process.pid

    @property
    def exitcode(self) -> int | None:
        """Return the child exit code, or ``None`` while it is running."""
        return self._process.exitcode

    @property
    def is_alive(self) -> bool:
        """Return whether the child process is currently alive."""
        return self._process.is_alive()


@contextmanager
def _cpu_scheduling_environment(
    config: CpuSchedulingCfg | None, torch_num_threads: int | None = None
) -> Iterator[None]:
    """Scope spawn's inherited policy; never configure the parent runtime."""
    from motrix_rl.cpu_scheduling import get_configured_placement

    if get_configured_placement() is not None:
        raise RuntimeError("worker spawning requires an unconfigured parent; use a fresh training process")
    if torch_num_threads is not None and config is not None:
        if config.placement == "topology":
            raise ValueError("explicit Torch thread budget cannot combine with required topology placement")
        config = CpuSchedulingCfg("default")
    key = "MOTRIX_WORKER_CPU_SCHEDULING"
    previous = os.environ.get(key)
    try:
        if config is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = config.placement
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


class Worker(ABC):
    """Describe one spawn-compatible child task.

    Subclasses store only configuration and multiprocessing-safe IPC objects.
    Runtime-only objects such as environments, threads, writers, and simulator
    handles belong in :meth:`run`.
    """

    @abstractmethod
    def run(self, context: WorkerContext) -> None:
        """Run the child task with an explicitly borrowed runtime context."""
        raise NotImplementedError

    def start(
        self,
        ctx: BaseContext,
        *,
        name: str | None = None,
        placement: WorkerPlacement | None = None,
        runtime: WorkerRuntime | None = None,
    ) -> WorkerHandle:
        """Start this task and return its parent-side lifecycle handle."""
        worker_name = name or type(self).__name__
        worker_placement = placement or WorkerPlacement()
        worker_runtime = runtime or WorkerRuntime()
        if worker_placement.cpus or worker_placement.numa_node is not None or worker_placement.cpu_spec is not None:
            resources = resolve_cpu_resources(
                CpuResourceConstraints(
                    cpus=worker_placement.cpus,
                    numa_node=worker_placement.numa_node,
                    cpu_spec=worker_placement.cpu_spec,
                )
            )
            worker_placement = WorkerPlacement(
                numa_node=resources.numa_node, cpus=resources.cpus, cpu_spec=worker_placement.cpu_spec
            )
        error_rx, error_tx = ctx.Pipe(duplex=False)
        process = ctx.Process(
            target=_worker_bootstrap,
            args=(self, worker_placement, worker_name, worker_runtime, error_rx, error_tx),
            name=worker_name,
        )
        # Spawn children inherit fd 1/2 across Process.start(); the guard makes
        # import-time output land in the worker log instead of the terminal.
        guard = inherit_log_stdio(worker_runtime.log_path) if worker_runtime.log_path is not None else nullcontext()
        try:
            with guard, _cpu_scheduling_environment(worker_runtime.cpu_scheduling, worker_runtime.torch_num_threads):
                with spawn_placement(
                    worker_placement.numa_node,
                    worker_name,
                    worker_placement.cpus if hasattr(os, "sched_getaffinity") else (),
                ):
                    process.start()
        except BaseException:
            error_rx.close()
            process.close()
            raise
        finally:
            error_tx.close()
        return WorkerHandle(process, name=worker_name, placement=worker_placement, errors=error_rx)


def _worker_bootstrap(
    worker: Worker,
    placement: WorkerPlacement,
    worker_name: str,
    runtime: WorkerRuntime,
    error_rx: Connection,
    error_tx: Connection,
) -> None:
    error_rx.close()
    try:
        _run_worker(worker, placement, worker_name, runtime)
    except BaseException as exc:
        if not isinstance(exc, (KeyboardInterrupt, SystemExit)) or (
            isinstance(exc, SystemExit) and exc.code not in (None, 0)
        ):
            # A single bounded packet stays below the pipe capacity even when
            # the parent is not polling. Full traceback is printed by Process.
            report = traceback.format_exc().encode("utf-8")
            if len(report) > 2048:
                report = b"[traceback truncated; see worker log]\n" + report[-2000:]
            try:
                error_tx.send_bytes(report)
            except (BrokenPipeError, EOFError, OSError):
                pass
        raise
    finally:
        error_tx.close()


def _run_worker(worker: Worker, placement: WorkerPlacement, worker_name: str, runtime: WorkerRuntime) -> None:
    """Apply placement, runtime settings and seeds, then invoke the worker task."""
    if runtime.log_path is not None:
        configure_process_logging(runtime.log_path)
    apply_binding(worker_name, placement.numa_node, list(placement.cpus))
    thread_budget = runtime.torch_num_threads
    if thread_budget is None and placement.cpu_spec is not None:
        from motrix_rl.cpu_scheduling import get_configured_placement

        if get_configured_placement() is None:
            thread_budget = len(placement.cpus)
    if thread_budget is not None or runtime.seed is not None:
        import torch

        if thread_budget is not None:
            torch.set_num_threads(thread_budget)
        if runtime.seed is not None:
            import random

            import numpy as np

            random.seed(runtime.seed)
            # NumPy's legacy global RNG accepts only unsigned 32-bit seeds.
            np.random.seed(runtime.seed % (2**32))
            torch.manual_seed(runtime.seed)
    from motrix_rl.cpu_scheduling import CpuSchedulingSession, get_configured_placement

    placement_plan = get_configured_placement() if runtime.cpu_scheduling is not None else None
    session = CpuSchedulingSession(placement_plan) if placement_plan is not None else None
    try:
        worker.run(WorkerContext(session))
    finally:
        if session is not None:
            session.close()
