# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Fast topology selection contracts using synthetic Linux sysfs trees."""

from pathlib import Path

import pytest

from motrix_rl.cpu_scheduling import CpuPlacement, select_cpu_placement


def _cpu(
    root: Path,
    cpu: int,
    core: int,
    *,
    package: int = 0,
    node: int | None = 0,
    l3: str = "0-255",
) -> None:
    cpu_root = root / f"cpu{cpu}"
    topology = cpu_root / "topology"
    topology.mkdir(parents=True)
    (topology / "physical_package_id").write_text(str(package))
    (topology / "core_id").write_text(str(core))
    if node is not None:
        (cpu_root / f"node{node}").mkdir()
    # Cache index is not the cache level: do not assume index3 is L3.
    for index, level in ((0, 1), (7, 3)):
        cache = cpu_root / f"cache/index{index}"
        cache.mkdir(parents=True)
        (cache / "level").write_text(str(level))
        (cache / "shared_cpu_list").write_text(l3)


def test_sparse_smt_mask_selects_distinct_cores_and_wide_primary_place(tmp_path: Path) -> None:
    representatives = (2, 6, 10, 14, 18, 22, 26, 30)
    siblings = tuple(cpu + 100 for cpu in representatives)
    for core, (cpu, sibling) in enumerate(zip(representatives, siblings, strict=True)):
        _cpu(tmp_path, cpu, core, l3="2,6,10,14,18,22,26,30,102,106,110,114,118,122,126,130\n")
        _cpu(tmp_path, sibling, core, l3="2,6,10,14,18,22,26,30,102,106,110,114,118,122,126,130\n")
    allowed = tuple(reversed(representatives + siblings))
    result = select_cpu_placement(allowed, sysfs_root=tmp_path)
    assert result == CpuPlacement(primary=2, workers=representatives[1:], allowed=tuple(sorted(allowed)))
    assert result.omp_places == (
        "{2,6,10,14,18,22,26,30,102,106,110,114,118,122,126,130},{6},{10},{14},{18},{22},{26},{30}"
    )


def test_only_allowed_smt_siblings_are_candidates(tmp_path: Path) -> None:
    for cpu in range(16):
        _cpu(tmp_path, cpu, cpu % 8)
    result = select_cpu_placement(range(8, 16), sysfs_root=tmp_path)
    assert result.primary == 8
    assert result.workers == tuple(range(9, 16))
    assert result.allowed == tuple(range(8, 16))


def test_core_identity_includes_physical_package(tmp_path: Path) -> None:
    for cpu in range(8):
        _cpu(tmp_path, cpu, cpu % 4, package=cpu // 4)
    result = select_cpu_placement(range(8), sysfs_root=tmp_path)
    assert (result.primary, *result.workers) == tuple(range(8))


@pytest.mark.parametrize("split", ["l3", "numa", "smt"])
def test_does_not_fallback_across_domains_or_count_smt_twice(tmp_path: Path, split: str) -> None:
    for cpu in range(8):
        _cpu(
            tmp_path,
            cpu,
            cpu % 4 if split == "smt" else cpu,
            node=cpu // 4 if split == "numa" else 0,
            l3=("0-3" if cpu < 4 else "4-7") if split == "l3" else "0-7",
        )
    with pytest.raises(ValueError, match="8 physical cores.*L3.*NUMA"):
        select_cpu_placement(range(8), sysfs_root=tmp_path)


def test_chooses_qualifying_domain_not_first_or_largest_logical_group(tmp_path: Path) -> None:
    for cpu in range(16):
        _cpu(tmp_path, cpu, cpu % 4, l3="0-15")
    for cpu in range(20, 30):
        _cpu(tmp_path, cpu, cpu, node=1, l3="20-29")
    result = select_cpu_placement([*range(16), *range(20, 30)], sysfs_root=tmp_path)
    assert (result.primary, *result.workers) == tuple(range(20, 28))


@pytest.mark.parametrize(
    "field,value",
    [
        ("topology/core_id", "-1"),
        ("topology/physical_package_id", "broken"),
        ("cache/index7/level", "2"),
        ("cache/index7/shared_cpu_list", "8-2"),
        ("cache/index7/shared_cpu_list", "1-7"),
    ],
)
def test_invalid_topology_fails_explicitly(tmp_path: Path, field: str, value: str) -> None:
    for cpu in range(8):
        _cpu(tmp_path, cpu, cpu)
    (tmp_path / "cpu0" / field).write_text(value)
    with pytest.raises(RuntimeError, match="CPU 0 topology"):
        select_cpu_placement(range(8), sysfs_root=tmp_path)


def test_missing_topology_does_not_fallback(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="CPU 0 topology"):
        select_cpu_placement(range(8), sysfs_root=tmp_path)


def test_missing_numa_topology_does_not_assume_node_zero(tmp_path: Path) -> None:
    for cpu in range(8):
        _cpu(tmp_path, cpu, cpu, node=None)
    with pytest.raises(RuntimeError, match="exactly one NUMA node"):
        select_cpu_placement(range(8), sysfs_root=tmp_path)


@pytest.mark.parametrize("allowed", [(), (-1, 0)])
def test_invalid_allowed_mask(tmp_path: Path, allowed: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="non-negative CPU IDs"):
        select_cpu_placement(allowed, sysfs_root=tmp_path)
