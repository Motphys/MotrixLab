# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Resource constraints are intersected with availability, never substituted."""

import pytest

from motrix_rl import numa
from motrix_rl.cpu_scheduling import CpuResourceConstraints, CpuResources, resolve_cpu_resources


@pytest.fixture
def available(monkeypatch: pytest.MonkeyPatch) -> set[int]:
    cpus = {2, 4, 6, 8, 10}
    monkeypatch.setattr(numa, "available_cpu_ids", lambda: cpus.copy())
    monkeypatch.setattr(numa, "numa_node_cpus", lambda node: {0: [0, 2, 4, 6], 1: [8, 10, 12]}[node])
    return cpus


def test_no_constraints_returns_sorted_inherited_cpus(available: set[int]) -> None:
    assert resolve_cpu_resources() == CpuResources(cpus=(2, 4, 6, 8, 10), numa_node=None)
    assert resolve_cpu_resources(CpuResourceConstraints()) == resolve_cpu_resources()


def test_cpu_ids_are_clamped_and_deduplicated(available: set[int]) -> None:
    constraints = CpuResourceConstraints(cpus=(99, 8, 2, 8, 0))
    assert resolve_cpu_resources(constraints) == CpuResources(cpus=(2, 8), numa_node=None)


def test_numa_cpus_never_expand_inherited_availability(available: set[int]) -> None:
    assert resolve_cpu_resources(CpuResourceConstraints(numa_node=1)) == CpuResources(cpus=(8, 10), numa_node=1)


def test_all_requested_limits_intersect(available: set[int]) -> None:
    constraints = CpuResourceConstraints(cpus=(2, 4, 8, 99), numa_node=0, cpu_spec="4:10")
    assert resolve_cpu_resources(constraints) == CpuResources(cpus=(4,), numa_node=0)


def test_cpu_spec_uses_shared_range_parser(available: set[int]) -> None:
    constraints = CpuResourceConstraints(cpu_spec="0:4,8,8,99")
    assert resolve_cpu_resources(constraints) == CpuResources(cpus=(2, 4, 8), numa_node=None)


@pytest.mark.parametrize(
    "constraints",
    [
        CpuResourceConstraints(cpus=(99,)),
        CpuResourceConstraints(cpu_spec="99:100"),
        CpuResourceConstraints(cpu_spec=""),
        CpuResourceConstraints(cpu_spec=" , "),
        CpuResourceConstraints(cpus=(8, 10), numa_node=0),
        CpuResourceConstraints(cpus=(2, 4), cpu_spec="8,10"),
    ],
)
def test_empty_effective_request_fails(available: set[int], constraints: CpuResourceConstraints) -> None:
    with pytest.raises(ValueError, match="no available CPUs"):
        resolve_cpu_resources(constraints)


def test_empty_inherited_set_fails_before_parsing_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(numa, "available_cpu_ids", lambda: set())
    with pytest.raises(ValueError, match="no inherited CPUs"):
        resolve_cpu_resources(CpuResourceConstraints(cpu_spec="0:4"))


def test_invalid_cpu_spec_is_not_silently_ignored(available: set[int]) -> None:
    with pytest.raises(ValueError, match="invalid core spec"):
        resolve_cpu_resources(CpuResourceConstraints(cpu_spec="cpu2"))


def test_resources_are_resolved_without_changing_affinity(available: set[int], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(numa.os, "sched_setaffinity", lambda *args: pytest.fail("resolution must not apply affinity"))
    resolve_cpu_resources(CpuResourceConstraints(cpus=(2, 4), numa_node=0))
    assert available == {2, 4, 6, 8, 10}


def test_empty_numa_allocation_fails(available: set[int], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(numa, "numa_node_cpus", lambda node: [])
    with pytest.raises(ValueError, match="no available CPUs"):
        resolve_cpu_resources(CpuResourceConstraints(numa_node=7))


def test_unknown_numa_node_propagates_boundary_error(available: set[int], monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(node: int) -> list[int]:
        raise ValueError(f"unknown NUMA node {node}")

    monkeypatch.setattr(numa, "numa_node_cpus", unavailable)
    with pytest.raises(ValueError, match="unknown NUMA node 9"):
        resolve_cpu_resources(CpuResourceConstraints(numa_node=9))
