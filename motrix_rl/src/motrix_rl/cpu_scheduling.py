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
    """One primary and seven workers; allowed preserves the caller's CPU mask."""

    primary: int
    workers: tuple[int, ...]
    allowed: tuple[int, ...]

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


def select_cpu_placement(allowed: Iterable[int], *, sysfs_root: Path = Path("/sys/devices/system/cpu")) -> CpuPlacement:
    """Select eight distinct (package, core) pairs in one L3 and NUMA domain.

    The caller supplies the allowed logical CPUs, normally from sched_getaffinity.
    Choose the lowest logical CPU per physical core, then the lexicographically
    first qualifying team. No affinity, environment or runtime state is changed.
    Missing/invalid sysfs topology raises RuntimeError; an empty CPU mask or a
    mask without a qualifying eight-core domain raises ValueError. No fallback
    to logical-CPU counting or cross-domain placement is performed.
    """
    allowed_cpus = tuple(sorted(set(allowed)))
    if not allowed_cpus or any(cpu < 0 for cpu in allowed_cpus):
        raise ValueError("allowed must contain non-negative CPU IDs")

    domains: dict[tuple[int, tuple[int, ...]], dict[tuple[int, int], int]] = {}
    for cpu in allowed_cpus:
        cpu_root = sysfs_root / f"cpu{cpu}"
        try:
            package = int((cpu_root / "topology/physical_package_id").read_text())
            core = int((cpu_root / "topology/core_id").read_text())
            if package < 0 or core < 0:
                raise ValueError("physical package/core IDs are unavailable")
            nodes = sorted(cpu_root.glob("node[0-9]*"))
            if len(nodes) != 1:
                raise ValueError("expected exactly one NUMA node")
            node = int(nodes[0].name.removeprefix("node"))
            l3_domains = []
            for cache in sorted((cpu_root / "cache").glob("index*")):
                if int((cache / "level").read_text()) == 3:
                    l3_domains.append(_parse_cpulist((cache / "shared_cpu_list").read_text()))
            if len(l3_domains) != 1 or cpu not in l3_domains[0]:
                raise ValueError("expected one L3 cache containing this CPU")
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot read CPU {cpu} topology from {cpu_root}: {error}") from error
        cores = domains.setdefault((node, l3_domains[0]), {})
        cores.setdefault((package, core), cpu)

    teams = [tuple(sorted(cores.values())[:8]) for cores in domains.values() if len(cores) >= 8]
    if not teams:
        raise ValueError("allowed CPUs do not contain 8 physical cores sharing one L3 cache and NUMA node")
    primary, *workers = min(teams)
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
    settings = {"OMP_NUM_THREADS": "8", "OMP_PLACES": placement.omp_places, "OMP_PROC_BIND": "close"}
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
    placement: Literal["default", "topology"] | None = None,
) -> CpuPlacement | None:
    """Configure CPU waiting and optional placement in one pre-runtime call.

    ``None`` reads the placement request from the environment. A trainer only
    establishes waiting defaults; placement belongs to collector children.
    External callers such as benchmarks can request topology directly without
    managing environment markers. Call before importing Torch or simulators.
    """
    requested = os.environ.get("MOTRIX_CPU_PLACEMENT", "default") if placement is None else placement
    if requested not in ("default", "topology"):
        raise ValueError(f"unsupported CPU placement: {requested!r}")
    result = None
    if role != "trainer" and requested == "topology":
        result = get_configured_placement() or configure_cpu_placement()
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
    if (
        runtime.omp_get_num_places(),
        runtime.omp_get_proc_bind(),
        runtime.omp_get_max_threads(),
        runtime.omp_get_dynamic(),
    ) != (8, 3, 8, 0):
        raise RuntimeError("OpenMP did not apply the requested eight-thread close placement")
    places = []
    for index in range(8):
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
    """Pin the sampling caller until exit; reject compilation while pinned.

    The caller must warm its real paths first. A guard miss fails rather than
    retrying a possibly partially executed sampling step. No env/RNG work is
    performed by this context manager.
    """
    import torch

    previous = os.sched_getaffinity(0)
    if previous != set(placement.allowed):
        raise RuntimeError("collector CPU placement requires its original wide affinity")
    validate_gnu_runtime(torch.__file__)
    try:
        with torch.compiler.set_stance("fail_on_recompile"):
            os.sched_setaffinity(0, {placement.primary})
            yield
    finally:
        os.sched_setaffinity(0, previous)
