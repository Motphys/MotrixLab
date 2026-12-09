# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared Torch compilation and CPU thread policy for step and reset kernels."""

from __future__ import annotations

import os
from typing import Any

import torch


def compile_options() -> dict[str, Any]:
    """Inductor options for compiled term schedules.

    The process intra-op pool is capped by batch size by default (see
    ``apply_default_thread_cap``): manager-sized batch loops keep a small
    pool fully busy, and wider pools add fork/join overhead faster than they
    add throughput. Compiled graphs default to the same pool;
    ``MOTRIX_TORCH_COMPILE_THREADS`` overrides just the graphs.
    """
    if torch.get_default_device().type == "cuda":
        return {}
    threads = int(os.environ.get("MOTRIX_TORCH_COMPILE_THREADS", "0")) or torch.get_num_threads()
    # Inductor serializes any loop whose per-thread work would fall below
    # ``cpp.min_chunk_size`` (default 512 — with a capped pool that means
    # whole-batch loops under a few thousand elements run single-threaded
    # inside ``#pragma omp single``). Manager term loops are exactly that
    # size, so lower the threshold to let them parallelize; 64 measured
    # fastest on 192-core EPYC (2048–8192 envs) and 16-core desktop hosts.
    chunk = int(os.environ.get("MOTRIX_TORCH_MIN_CHUNK", "64"))
    options: dict[str, Any] = {"cpp.threads": threads, "cpp.min_chunk_size": chunk}
    # The launcher enables C++ wrappers for Manager CPU kernels only. A global
    # TORCHINDUCTOR_CPP_WRAPPER would also affect GPU policy compilation.
    if os.environ.get("MOTRIX_CPU_COMPILE_WRAPPER") == "1" and "TORCHINDUCTOR_CPP_WRAPPER" not in os.environ:
        options["cpp_wrapper"] = True
    return options


def apply_default_thread_cap(num_envs: int) -> None:
    """Cap the process intra-op thread pool unless OMP_NUM_THREADS is set.

    ``OMP_NUM_THREADS`` is respected outright. Otherwise an existing pool
    below the cap is left unchanged, while a larger pool is capped at
    ``min(16, max(8, num_envs // 256))`` threads. Larger batches amortize a
    wider pool over longer loops, so the cap grows with the batch — measured
    optima on the 192-core EPYC host: 8 threads at 2048 envs (11.3ms vs 12.9
    at 32 and 33.8 uncapped), 16 at 4096 and 8192 (16.9/27.3ms); the curve is
    shallow, so the heuristic stays within ~4% of the best fixed value across
    the 2048–8192 range.
    """
    if torch.get_default_device().type != "cpu" or os.environ.get("OMP_NUM_THREADS"):
        return
    # Torch may default to physical cores while os.cpu_count() reports
    # logical CPUs. A smaller pool is not evidence of a caller override.
    current = torch.get_num_threads()
    capped = min(16, max(8, num_envs // 256), current)
    if capped < current:
        torch.set_num_threads(capped)
