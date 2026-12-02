# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""File-backed stdio/logging isolation for spawned worker processes.

A parent that owns a live console cannot let worker output reach the shared
terminal: spawn children re-import heavy modules and may print (banners,
warnings, native output) before their entry function runs, and C-level writes
bypass Python logging entirely. The helpers here route both phases to a
per-worker log file while keeping the file append-open for restarts.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def inherit_log_stdio(log_file: Path):
    """Parent-side spawn guard: point fd 1/2 at the worker's log file while starting it.

    Spawn children inherit the parent's terminal fds and re-import modules
    BEFORE their entry function runs, so import-time output would land raw on
    the shared terminal. Holding the log file on fd 1/2 across
    ``Process.start()`` makes the child inherit it from its first instruction;
    the parent's own fds are restored immediately afterwards.

    fd 1/2 are process-global: keep the guarded region short, do not render
    console output from the parent inside it, and do not start workers from
    multiple threads concurrently.
    """
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    log_fd = os.open(str(log_file), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    saved_stdout, saved_stderr = os.dup(1), os.dup(2)
    try:
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)
        os.close(log_fd)


def configure_process_logging(log_file: Path) -> None:
    """Child-side: route logging and fd 1/2 to the worker's log file.

    Call this before any heavy initialization in the child entry function so
    later stdout/stderr output, warnings, tracebacks and native writes stay out
    of the parent's console and remain inspectable under the run's ``logs/``
    directory. Immediate failure reporting keeps its own channel (error queue
    or pipe); the log file is the full-output record.
    """
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        filename=str(log_file),
        filemode="a",
        force=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    log_fd = os.open(str(log_file), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    os.close(log_fd)
    # Rebind the Python stream objects: a replaced sys.stdout (capture tools,
    # embedding hosts) may hold a different fd, and stale buffering would
    # otherwise send Python-level output to the pre-redirect destination.
    sys.stdout = os.fdopen(os.dup(1), "w", buffering=1)
    sys.stderr = os.fdopen(os.dup(2), "w", buffering=1)
