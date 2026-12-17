# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Process CPU placement and caller-owned primary affinity.

Startup configuration stays runtime-free; Torch is imported only when entering
sampling. The OpenMP pool is process-owned, not environment-private.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable, Iterable, Iterator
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
class CpuSchedulingCfg:
    """Process-start CPU scheduling request, independent of application roles."""

    placement: Literal["auto", "default", "topology"] = "auto"


def resolve_cpu_scheduling(placement: Literal["auto", "default", "topology"] | None = None) -> CpuSchedulingCfg:
    """Resolve launcher options once; an explicit non-auto selection wins over the environment."""
    requested = os.environ.get("MOTRIX_CPU_PLACEMENT", "auto") if placement in (None, "auto") else placement
    if requested not in ("auto", "default", "topology"):
        raise ValueError(f"unsupported CPU placement: {requested!r}")
    return CpuSchedulingCfg(placement=requested)


@dataclass(frozen=True)
class CpuResourceConstraints:
    """Caller-requested limits; the framework detects the effective CPU set."""

    cpus: tuple[int, ...] = ()
    numa_node: int | None = None
    cpu_spec: str | None = None


@dataclass(frozen=True)
class CpuResources:
    """Available CPUs after inherited and requested limits have been intersected."""

    cpus: tuple[int, ...]
    numa_node: int | None


def resolve_cpu_resources(constraints: CpuResourceConstraints | None = None) -> CpuResources:
    """Resolve CPU constraints without changing affinity or expanding availability.

    An empty ``cpus`` tuple means no CPU-ID restriction. A provided ``cpu_spec``
    is an explicit request, including an empty string; a request with no usable
    CPUs fails instead of silently disabling pinning.
    """
    from motrix_rl.numa import available_cpu_ids, numa_node_cpus, resolve_worker_cpus

    requested = constraints or CpuResourceConstraints()
    available = available_cpu_ids()
    if not available:
        raise ValueError("no inherited CPUs are available")
    effective = available.copy()
    if requested.numa_node is not None:
        effective &= set(numa_node_cpus(requested.numa_node))
    if requested.cpus:
        effective &= set(requested.cpus)
    if requested.cpu_spec is not None:
        effective &= resolve_worker_cpus(requested.cpu_spec, "cpu_spec")
    if not effective:
        raise ValueError("CPU resource constraints contain no available CPUs")
    return CpuResources(cpus=tuple(sorted(effective)), numa_node=requested.numa_node)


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


def select_learner_cores(
    scheduling: CpuSchedulingCfg | None,
    domains: tuple[tuple[int, ...], ...],
    *,
    sysfs_root: Path = Path("/sys/devices/system/cpu"),
) -> tuple[tuple[int, ...], ...]:
    """Reserve one physical core per accelerator learner, leaving at least 32 for collection.

    Each domain lists the logical CPUs available to a rank. Return all allowed
    SMT siblings per reserved core, or no reservations if any rank cannot fit.
    """
    if sys.platform != "linux" or scheduling is None or scheduling.placement == "default":
        return ()
    if any(key in os.environ for key in _OVERRIDE_KEYS):
        return ()
    try:
        allowed = os.sched_getaffinity(0)
        if len(allowed) < 32 + len(domains):
            return ()
        cores: dict[int, tuple[int, ...]] = {}
        for cpu in sorted(allowed):
            if cpu in cores:
                continue
            path = sysfs_root / f"cpu{cpu}/topology/thread_siblings_list"
            siblings = tuple(i for i in _parse_cpulist(path.read_text()) if i in allowed)
            if cpu not in siblings:
                return ()
            for sibling in siblings:
                cores[sibling] = siblings
    except (OSError, ValueError):
        return ()
    if len(set(cores.values())) < 32 + len(domains):
        return ()
    reserved: list[tuple[int, ...]] = []
    for domain in domains:
        candidates = {cores[i] for i in domain if i in cores and cores[i][0] == i}.difference(reserved)
        if not candidates:
            return ()
        reserved.append(max(candidates))
    return tuple(reserved)


@contextmanager
def async_learner_affinity(scheduling: CpuSchedulingCfg | None, *, cuda: bool) -> Iterator[Callable[[], None]]:
    """Spawn the collector on the remaining CPUs, then pin the in-process learner before updates."""
    if not cuda or sys.platform != "linux":
        yield lambda: None
        return
    allowed = os.sched_getaffinity(0)
    reserved = select_learner_cores(scheduling, (tuple(allowed),))
    if not reserved:
        yield lambda: None
        return
    core = reserved[0]
    try:
        os.sched_setaffinity(0, allowed.difference(core))
        yield lambda: os.sched_setaffinity(0, {core[0]})
    finally:
        os.sched_setaffinity(0, allowed)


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


def _apply_cpu_placement(placement: CpuPlacement) -> CpuPlacement:
    global _configured_placement
    os.environ.update(
        {
            "OMP_NUM_THREADS": str(placement.num_threads),
            "OMP_PLACES": placement.omp_places,
            "OMP_PROC_BIND": "close",
        }
    )
    _configured_placement = placement
    return placement


def initialize_cpu_scheduling(config: CpuSchedulingCfg | None = None) -> CpuPlacement | None:
    """Configure waiting and optional placement in one pre-runtime call.

    Without an explicit config, use the automatic policy. Launchers decide
    which processes receive this config; this module does not interpret
    application roles or role-specific environment variables. Call before
    importing Torch.
    """
    apply_default_wait_policy()
    requested = (config or CpuSchedulingCfg()).placement
    if requested not in ("auto", "default", "topology"):
        raise ValueError(f"unsupported CPU placement: {requested!r}")
    if _configured_placement is not None:
        if requested == "default":
            raise RuntimeError("CPU placement is already initialized; disable it in a fresh process")
        return _configured_placement
    if requested == "default":
        return None
    try:
        if sys.platform != "linux":
            raise RuntimeError("topology CPU placement requires Linux")
        if "torch" in sys.modules:
            raise RuntimeError("topology CPU placement must be configured before importing Torch")
        overrides = [key for key in _OVERRIDE_KEYS if key in os.environ]
        if overrides:
            raise ValueError(f"topology CPU placement cannot override explicit settings: {', '.join(overrides)}")
        placement = select_cpu_placement(resolve_cpu_resources().cpus)
        if requested == "auto":
            torch_package = distribution("torch")
            bundled_gnu = list(Path(torch_package.locate_file("torch/lib")).glob("libgomp*"))
            loaded = any(
                "libgomp" in line or "libiomp" in line or "libomp." in line
                for line in Path("/proc/self/maps").read_text().splitlines()
            )
            if len(bundled_gnu) != 1 or loaded:
                return None
    except (OSError, RuntimeError, ValueError, PackageNotFoundError):
        if requested == "auto":
            return None
        raise
    result = _apply_cpu_placement(placement)
    os.environ["MOTRIX_CPU_COMPILE_WRAPPER"] = "1"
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


class CpuSchedulingSession:
    """Own caller placement between explicit activation and session close.

    The caller completes initialization while its affinity remains wide, then
    activates the session at its execution boundary. This does not promise that
    all possible future runtime/shape branches have been initialized.
    """

    def __init__(self, placement: CpuPlacement | None) -> None:
        self._placement = placement
        self._scope = ExitStack()
        self._active = False

    @property
    def enabled(self) -> bool:
        return self._placement is not None

    def activate(self) -> None:
        """Activate caller placement once initialization has succeeded."""
        if self._placement is not None and not self._active:
            self._scope.enter_context(pinned_primary(self._placement))
            self._active = True

    def close(self) -> None:
        self._scope.close()
        self._active = False


@contextmanager
def pinned_primary(placement: CpuPlacement) -> Iterator[None]:
    """Pin the sampling caller without changing Torch compilation semantics.

    The caller warms its initial sampling path first. Later guard misses use
    Torch's normal recompilation and cache behavior; this scope neither retries
    sampling nor changes compiler stance. Compiler children may inherit the
    primary mask if a new graph is compiled while sampling is pinned.
    """
    import torch

    previous = os.sched_getaffinity(0)
    if previous != set(placement.allowed):
        raise RuntimeError("CPU placement requires its original wide affinity")
    validate_gnu_runtime(torch.__file__)
    try:
        os.sched_setaffinity(0, {placement.primary})
        yield
    finally:
        os.sched_setaffinity(0, previous)
