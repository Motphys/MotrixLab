# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Opt-in CPU placement and collector-owned primary affinity.

Startup configuration stays runtime-free; Torch is imported only when entering
sampling. The OpenMP pool is process-owned, not environment-private.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Literal


def apply_default_wait_policy() -> None:
    """Preserve caller policy; otherwise briefly spin before sleeping.

    Call from the launcher before importing Torch/OpenMP. This does not change
    a runtime that was already initialized by the embedding application.
    """
    if "OMP_WAIT_POLICY" not in os.environ:
        os.environ.setdefault("GOMP_SPINCOUNT", "10000")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")


@dataclass(frozen=True)
class CpuPlacement:
    """One primary and physical-core workers, preserving the caller's CPU mask."""

    primary: int
    workers: tuple[int, ...]
    allowed: tuple[int, ...]

    @property
    def num_threads(self) -> int:
        return len(self.workers) + 1

    @property
    def omp_places(self) -> str:
        """Keep the primary place wide and pin each worker to one logical CPU."""
        wide = "{" + ",".join(map(str, self.allowed)) + "}"
        return ",".join((wide, *(f"{{{cpu}}}" for cpu in self.workers)))


def _parse_cpulist(value: str) -> tuple[int, ...]:
    cpus: set[int] = set()
    for part in value.strip().split(","):
        bounds = part.split("-")
        if len(bounds) == 1:
            start = end = int(bounds[0])
        elif len(bounds) == 2:
            start, end = map(int, bounds)
        else:
            raise ValueError(f"Invalid CPU list: {value!r}")
        if start < 0 or end < start:
            raise ValueError(f"Invalid CPU list: {value!r}")
        cpus.update(range(start, end + 1))
    return tuple(sorted(cpus))


def select_cpu_placement(
    allowed: Iterable[int], num_threads: int = 32, *, sysfs_root: Path = Path("/sys/devices/system/cpu")
) -> CpuPlacement:
    """Select physical cores in one NUMA node, using as few L3 domains as possible.

    The caller supplies the allowed logical CPUs, normally from sched_getaffinity.
    Use the lowest allowed logical CPU per (package, core), fill the largest L3
    groups first, and break ties by CPU IDs. No affinity or runtime state changes.
    Missing/invalid sysfs topology raises RuntimeError; insufficient physical cores
    in a single NUMA node raises ValueError. SMT siblings never count twice.
    """
    if num_threads < 1:
        raise ValueError("num_threads must be positive")
    allowed_cpus = tuple(sorted(set(allowed)))
    if not allowed_cpus or any(cpu < 0 for cpu in allowed_cpus):
        raise ValueError("allowed must contain non-negative CPU IDs")

    nodes: dict[int, dict[tuple[int, int], tuple[int, tuple[int, ...]]]] = {}
    for cpu in allowed_cpus:
        cpu_root = sysfs_root / f"cpu{cpu}"
        try:
            package = int((cpu_root / "topology/physical_package_id").read_text())
            core = int((cpu_root / "topology/core_id").read_text())
            if package < 0 or core < 0:
                raise ValueError("physical package/core IDs are unavailable")
            numa_links = sorted(cpu_root.glob("node[0-9]*"))
            if len(numa_links) != 1:
                raise ValueError("expected exactly one NUMA node")
            node = int(numa_links[0].name.removeprefix("node"))
            l3_domains = []
            for cache in sorted((cpu_root / "cache").glob("index*")):
                if int((cache / "level").read_text()) == 3:
                    l3_domains.append(_parse_cpulist((cache / "shared_cpu_list").read_text()))
            if len(l3_domains) != 1 or cpu not in l3_domains[0]:
                raise ValueError("expected one L3 cache containing this CPU")
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot read CPU {cpu} topology from {cpu_root}: {error}") from error
        nodes.setdefault(node, {}).setdefault((package, core), (cpu, l3_domains[0]))

    teams: list[tuple[int, tuple[int, ...]]] = []
    for cores in nodes.values():
        caches: dict[tuple[int, ...], list[int]] = {}
        for cpu, cache in cores.values():
            caches.setdefault(cache, []).append(cpu)
        groups = sorted((tuple(sorted(cpus)) for cpus in caches.values()), key=lambda cpus: (-len(cpus), cpus))
        chosen: list[int] = []
        for cache_count, group in enumerate(groups, 1):
            chosen.extend(group[: num_threads - len(chosen)])
            if len(chosen) == num_threads:
                teams.append((cache_count, tuple(chosen)))
                break
    if not teams:
        raise ValueError(f"allowed CPUs do not contain {num_threads} distinct physical cores in one NUMA node")
    _, team = min(teams)
    primary, *workers = team
    return CpuPlacement(primary=primary, workers=tuple(workers), allowed=allowed_cpus)


# Spawn children restore this record from verified, marked startup settings.
_configured_placement: CpuPlacement | None = None

_OVERRIDE_KEYS = (
    "OMP_NUM_THREADS",
    "OMP_DYNAMIC",
    "MKL_NUM_THREADS",
    "OMP_PLACES",
    "OMP_PROC_BIND",
    "GOMP_CPU_AFFINITY",
    "KMP_AFFINITY",
    "KMP_HW_SUBSET",
    "OMP_THREAD_LIMIT",
    "OMP_NUM_TEAMS",
    "MOTRIX_TORCH_COMPILE_THREADS",
)


def get_configured_placement() -> CpuPlacement | None:
    """Return this process's recorded startup placement without configuring it."""
    return _configured_placement


def configure_cpu_placement() -> CpuPlacement:
    """Configure process-owned placement before importing Torch.

    This is process-owned OpenMP configuration, not a temporary pool lease.
    Existing runtime imports or explicit budgets/placement are never overridden.
    """
    global _configured_placement

    if sys.platform != "linux":
        raise RuntimeError("topology CPU placement requires Linux")
    if "torch" in sys.modules or "motrixsim" in sys.modules:
        raise RuntimeError("topology CPU placement must be configured before importing Torch or MotrixSim")
    marker = os.environ.get("MOTRIX_CPU_PLACEMENT_CONFIGURED")
    managed_keys = ("OMP_NUM_THREADS", "OMP_PLACES", "OMP_PROC_BIND")
    overrides = [key for key in _OVERRIDE_KEYS if key in os.environ and (marker is None or key not in managed_keys)]
    if overrides:
        raise ValueError(f"topology CPU placement cannot override explicit settings: {', '.join(overrides)}")
    placement = select_cpu_placement(os.sched_getaffinity(0))
    settings = {
        "OMP_NUM_THREADS": str(placement.num_threads),
        "OMP_PLACES": placement.omp_places,
        "OMP_PROC_BIND": "close",
    }
    if marker is not None:
        # A cooperation marker, not a security boundary: recompute against this
        # process's affinity rather than trusting inherited places blindly.
        if marker != "1" or any(os.environ.get(key) != value for key, value in settings.items()):
            raise ValueError("inherited topology CPU placement does not match this process's allowed CPUs and settings")
    else:
        os.environ.update(settings)
        os.environ["MOTRIX_CPU_PLACEMENT_CONFIGURED"] = "1"
    _configured_placement = placement
    return placement


def configure_from_environment() -> CpuPlacement | None:
    """Apply explicit ``MOTRIX_CPU_PLACEMENT=topology`` startup opt-in.

    Without that exact value this does nothing. A successful explicit launcher
    configuration is reused, including after runtime imports. Spawn children can
    adopt marked startup settings only after verifying them against their own
    topology and affinity; unmarked OMP variables are not adopted. This is a
    single-threaded process-start entry point, not concurrent reconfiguration.
    """
    if os.environ.get("MOTRIX_CPU_PLACEMENT") != "topology":
        return None
    if _configured_placement is not None:
        return _configured_placement
    return configure_cpu_placement()


def initialize_cpu_scheduling(
    *,
    role: Literal["trainer", "collector", "benchmark"],
    placement: Literal["auto", "default", "topology"] | None = None,
) -> CpuPlacement | None:
    """Configure CPU waiting and optional placement in one pre-runtime call.

    ``None`` reads the placement request from the environment. A trainer only
    establishes waiting defaults; placement belongs to collector children.
    External callers such as benchmarks can request topology directly without
    managing environment markers. Call before importing Torch or simulators.
    """
    requested = os.environ.get("MOTRIX_CPU_PLACEMENT", "auto") if placement is None else placement
    if requested not in ("auto", "default", "topology"):
        raise ValueError(f"unsupported CPU placement: {requested!r}")
    result = get_configured_placement()
    if requested == "default" and result is not None:
        raise RuntimeError("CPU placement is already initialized; disable it in a fresh process")
    if role != "trainer" and requested != "default" and result is None:
        if requested == "auto":
            # Automatic policy is optional: unsupported platforms/topology and
            # explicit caller budgets keep their existing scheduling unchanged.
            if sys.platform != "linux" or any(key in os.environ for key in _OVERRIDE_KEYS):
                apply_default_wait_policy()
                return None
            if "torch" in sys.modules or "motrixsim" in sys.modules:
                apply_default_wait_policy()
                return None
            try:
                select_cpu_placement(os.sched_getaffinity(0))
                torch_package = distribution("torch")
                bundled_gnu = list(Path(torch_package.locate_file("torch/lib")).glob("libgomp*"))
                loaded_runtime_paths = {
                    Path(line.split(maxsplit=5)[-1]).resolve()
                    for line in Path("/proc/self/maps").read_text().splitlines()
                    if "libgomp" in line or "libiomp" in line or "libomp." in line
                }
                if len(bundled_gnu) != 1 or loaded_runtime_paths:
                    apply_default_wait_policy()
                    return None
            except (OSError, RuntimeError, ValueError, PackageNotFoundError):
                apply_default_wait_policy()
                return None
        result = configure_cpu_placement()
    if result is not None:
        os.environ["MOTRIX_CPU_COMPILE_WRAPPER"] = "1"
    apply_default_wait_policy()
    return result


def validate_gnu_runtime(torch_file: str) -> None:
    """Reject runtime combinations for which the placement was not validated."""
    libraries = {
        Path(line.split(maxsplit=5)[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libgomp" in line or "libiomp" in line or "libomp." in line
    }
    bundled = {path.resolve() for path in (Path(torch_file).parent / "lib").glob("libgomp*")}
    # MotrixSim wheels can carry a private, renamed GNU runtime. It is not
    # Torch's team and must not be queried as if it were. Permit only files
    # owned by the installed backend distribution, never arbitrary same names.
    # This allowlist does not prove isolation or safety of multiple runtimes;
    # backend placement and concurrent runtime interaction remain unverified.
    backend_libraries: set[Path] = set()
    try:
        backend = distribution("motrixsim-core")
    except PackageNotFoundError:
        pass
    else:
        backend_libraries = {
            Path(backend.locate_file(file)).resolve() for file in backend.files or () if "libgomp" in file.name
        }
    torch_libraries = libraries & bundled
    if len(torch_libraries) != 1 or not libraries <= bundled | backend_libraries:
        raise RuntimeError("topology CPU placement found an unsupported OpenMP runtime combination")
    # Public OpenMP queries verify that startup settings actually took effect;
    # an extension may have initialized libgomp before Torch was imported.
    runtime = ctypes.CDLL(str(next(iter(torch_libraries))))
    runtime.omp_get_num_places.restype = ctypes.c_int
    runtime.omp_get_proc_bind.restype = ctypes.c_int
    runtime.omp_get_max_threads.restype = ctypes.c_int
    runtime.omp_get_dynamic.restype = ctypes.c_int
    placement = get_configured_placement()
    if placement is None:
        raise RuntimeError("OpenMP topology placement was not configured")
    num_threads = placement.num_threads
    if (
        runtime.omp_get_num_places(),
        runtime.omp_get_proc_bind(),
        runtime.omp_get_max_threads(),
        runtime.omp_get_dynamic(),
    ) != (num_threads, 3, num_threads, 0):
        raise RuntimeError(f"OpenMP did not apply the requested {num_threads}-thread close placement")
    places = []
    for index in range(num_threads):
        size = runtime.omp_get_place_num_procs(index)
        cpus = (ctypes.c_int * size)()
        runtime.omp_get_place_proc_ids(index, cpus)
        places.append("{" + ",".join(map(str, sorted(cpus))) + "}")
    if ",".join(places) != os.environ["OMP_PLACES"]:
        raise RuntimeError("OpenMP effective CPU places differ from the requested topology")


class CollectorCpuScheduling:
    """Own placement activation after a real sampling path succeeds.

    The first sampling call stays wide, so lazy environment kernels can compile
    without adding a synthetic transition. This is a lifecycle boundary, not a
    promise that all possible future reset/shape branches have been compiled.
    """

    def __init__(self) -> None:
        self._placement = get_configured_placement()
        self._scope = ExitStack()
        self._active = False

    def sampling_initialized(self) -> None:
        """Activate after successful initial sampling; failed calls do not activate."""
        if self._placement is not None and not self._active:
            self._scope.enter_context(pinned_primary(self._placement))
            self._active = True

    def close(self) -> None:
        self._scope.close()
        self._active = False


@contextmanager
def pinned_primary(placement: CpuPlacement) -> Iterator[None]:
    """Pin the sampling caller until exit without compiling new paths there.

    The caller must warm its real paths first. Cached graphs execute normally;
    guard misses execute eagerly in that same call, never compiling or replaying
    a partially executed sampling step. No env/RNG work is added by this scope.
    """
    import torch

    previous = os.sched_getaffinity(0)
    if previous != set(placement.allowed):
        raise RuntimeError("collector CPU placement requires its original wide affinity")
    validate_gnu_runtime(torch.__file__)
    try:
        with torch.compiler.set_stance("eager_on_recompile"):
            os.sched_setaffinity(0, {placement.primary})
            yield
    finally:
        os.sched_setaffinity(0, previous)
