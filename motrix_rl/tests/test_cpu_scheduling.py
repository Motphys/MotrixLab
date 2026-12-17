# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Placement startup never overwrites caller-owned policy."""

import os
import sys

import pytest

import motrix_rl.cpu_scheduling as cpu_placement
from motrix_rl.cpu_scheduling import CpuPlacement, CpuSchedulingCfg


@pytest.mark.skipif(sys.platform != "linux", reason="Linux affinity")
def test_learner_reservation_counts_physical_cores(tmp_path, monkeypatch):
    for key in cpu_placement._OVERRIDE_KEYS:
        monkeypatch.delenv(key, raising=False)
    allowed = set(range(34)) | {64, 96, 97}
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: allowed.copy())
    for cpu in allowed:
        topology = tmp_path / f"cpu{cpu}/topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(f"{cpu % 64},{cpu % 64 + 64}")

    def select(*domains: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
        return cpu_placement.select_learner_cores(CpuSchedulingCfg(), domains, sysfs_root=tmp_path)

    domain = tuple(allowed)
    assert select(domain, domain) == ((33, 97), (32, 96))
    allowed.difference_update({33, 97})
    assert select(domain) == ((32, 96),)
    assert select(domain, domain) == ()
    allowed.remove(32)
    assert select(domain) == ((96,),)
    allowed.remove(96)
    assert select(domain) == ()  # 32 cores despite 33 logical CPUs


@pytest.mark.skipif(sys.platform != "linux", reason="Linux affinity")
def test_parent_reservation_excludes_smt_and_restores_on_failure(monkeypatch):
    inherited = {1, 3, 11, 12}
    current = inherited.copy()
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: current.copy())
    monkeypatch.setattr(cpu_placement, "select_learner_cores", lambda scheduling, domains: ((3, 11),))

    def bind(pid: int, cpus: set[int]) -> None:
        nonlocal current
        assert pid == 0
        current = set(cpus)

    monkeypatch.setattr(os, "sched_setaffinity", bind)
    with pytest.raises(RuntimeError, match="training failed"):
        with cpu_placement.async_learner_affinity(CpuSchedulingCfg(), cuda=True) as pin:
            assert current == {1, 12}
            pin()
            assert current == {3}
            raise RuntimeError("training failed")
    assert current == inherited
    with cpu_placement.async_learner_affinity(CpuSchedulingCfg(), cuda=False) as pin:
        pin()
        assert current == inherited


def test_unified_startup_configures_policy_and_is_reusable(startup, monkeypatch):
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    config = CpuSchedulingCfg(placement="topology")
    first = cpu_placement.initialize_cpu_scheduling(config)
    assert first is not None
    assert cpu_placement.initialize_cpu_scheduling(config) is first
    assert os.environ["OMP_PLACES"] == first.omp_places
    assert os.environ["OMP_WAIT_POLICY"] == "ACTIVE"


@pytest.mark.parametrize("mode", ["", "off", "TOPOLOGY"])
def test_invalid_scheduling_config_is_rejected_before_initialization(startup, mode):
    config = CpuSchedulingCfg(placement=mode)
    with pytest.raises(ValueError, match="unsupported CPU placement"):
        cpu_placement.initialize_cpu_scheduling(config)
    assert cpu_placement.get_configured_placement() is None
    assert "OMP_PLACES" not in os.environ


def test_default_policy_does_not_configure_a_pool(startup, monkeypatch):
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    assert cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg(placement="default")) is None
    assert "OMP_PLACES" not in os.environ
    assert cpu_placement.get_configured_placement() is None


@pytest.fixture
def startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cpu_placement, "_configured_placement", None)
    monkeypatch.delenv("MOTRIX_CPU_PLACEMENT", raising=False)
    monkeypatch.setattr(cpu_placement.sys, "platform", "linux")
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "motrixsim", raising=False)
    for key in cpu_placement._OVERRIDE_KEYS:
        # Register even initially absent keys so startup writes are undone.
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    monkeypatch.setattr(cpu_placement.os, "sched_getaffinity", lambda _: set(range(64)))
    monkeypatch.setattr(
        cpu_placement,
        "select_cpu_placement",
        lambda allowed: CpuPlacement(primary=0, workers=tuple(range(1, 32)), allowed=tuple(sorted(allowed))),
    )


def test_startup_configures_wide_primary_without_changing_wait_policy(
    startup: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    monkeypatch.setenv("GOMP_SPINCOUNT", "42")
    # Register these mutations with monkeypatch before startup writes them.
    for key in ("OMP_NUM_THREADS", "OMP_PLACES", "OMP_PROC_BIND"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    placement = cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg("topology"))
    assert os.environ["OMP_NUM_THREADS"] == "32"
    assert os.environ["OMP_PROC_BIND"] == "close"
    assert os.environ["OMP_PLACES"] == placement.omp_places
    assert os.environ["OMP_WAIT_POLICY"] == "ACTIVE"
    assert os.environ["GOMP_SPINCOUNT"] == "42"


@pytest.mark.parametrize("key", cpu_placement._OVERRIDE_KEYS)
def test_explicit_policy_is_not_overwritten(startup: None, monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv(key, "user-value")
    with pytest.raises(ValueError, match="explicit settings"):
        cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg("topology"))
    assert os.environ[key] == "user-value"


def test_simulator_module_import_does_not_block_startup(startup, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "motrixsim", None)
    placement = cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg("topology"))
    assert placement is not None
    assert os.environ["OMP_PLACES"] == placement.omp_places


def test_already_loaded_runtime_is_rejected(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="before importing"):
        cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg("topology"))


def test_unsupported_platform_is_rejected(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cpu_placement.sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="requires Linux"):
        cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg("topology"))


def test_initialize_reuses_explicit_startup_record(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    placement = cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg("topology"))
    # A process can initialize another user after the runtime was imported.
    monkeypatch.setitem(sys.modules, "torch", None)
    config = CpuSchedulingCfg(placement="topology")
    assert cpu_placement.initialize_cpu_scheduling(config) is placement
    assert cpu_placement.initialize_cpu_scheduling(config) is placement


def test_initialize_configures_once(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    config = CpuSchedulingCfg(placement="topology")
    placement = cpu_placement.initialize_cpu_scheduling(config)
    assert placement is not None
    assert os.environ["OMP_PLACES"] == placement.omp_places
    monkeypatch.setitem(sys.modules, "torch", None)
    assert cpu_placement.initialize_cpu_scheduling(config) is placement


def test_initialize_does_not_infer_startup_record_from_omp_settings(
    startup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    with pytest.raises(ValueError, match="explicit settings"):
        cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg(placement="topology"))


def test_fresh_process_does_not_adopt_existing_omp_state(startup, monkeypatch):
    cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg("topology"))
    monkeypatch.setattr(cpu_placement, "_configured_placement", None)
    with pytest.raises(ValueError, match="explicit settings"):
        cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg("topology"))
