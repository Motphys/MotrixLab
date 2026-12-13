# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Placement startup never overwrites caller-owned policy."""

import os
import sys

import pytest

import motrix_rl.cpu_scheduling as cpu_placement
from motrix_rl.cpu_scheduling import CpuPlacement, CpuSchedulingCfg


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
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT_CONFIGURED", "")
    monkeypatch.delenv("MOTRIX_CPU_PLACEMENT_CONFIGURED")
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
    placement = cpu_placement.configure_cpu_placement()
    assert os.environ["OMP_NUM_THREADS"] == "32"
    assert os.environ["OMP_PROC_BIND"] == "close"
    assert os.environ["OMP_PLACES"] == placement.omp_places
    assert os.environ["OMP_WAIT_POLICY"] == "ACTIVE"
    assert os.environ["GOMP_SPINCOUNT"] == "42"


@pytest.mark.parametrize("key", cpu_placement._OVERRIDE_KEYS)
def test_explicit_policy_is_not_overwritten(startup: None, monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv(key, "user-value")
    with pytest.raises(ValueError, match="explicit settings"):
        cpu_placement.configure_cpu_placement()
    assert os.environ[key] == "user-value"


def test_already_loaded_runtime_is_rejected(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="before importing"):
        cpu_placement.configure_cpu_placement()


def test_unsupported_platform_is_rejected(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cpu_placement.sys, "platform", "win32")
    with pytest.raises(RuntimeError, match="requires Linux"):
        cpu_placement.configure_cpu_placement()


def test_initialize_reuses_explicit_startup_record(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    placement = cpu_placement.configure_cpu_placement()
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


def test_spawn_adopts_verified_inherited_policy(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cpu_placement.get_configured_placement() is None
    parent = cpu_placement.configure_cpu_placement()
    assert os.environ["MOTRIX_CPU_PLACEMENT_CONFIGURED"] == "1"
    inherited = dict(os.environ)
    # Model a fresh interpreter inheriting startup variables, not Python state.
    monkeypatch.setattr(cpu_placement, "_configured_placement", None)
    child = cpu_placement.initialize_cpu_scheduling(CpuSchedulingCfg(placement="topology"))
    assert child == parent
    assert cpu_placement.get_configured_placement() is child
    assert all(os.environ[key] == inherited[key] for key in ("OMP_NUM_THREADS", "OMP_PLACES", "OMP_PROC_BIND"))


@pytest.mark.parametrize(
    "key,value",
    [
        ("MOTRIX_CPU_PLACEMENT_CONFIGURED", "bad"),
        ("OMP_NUM_THREADS", "4"),
        ("OMP_PLACES", "{0}"),
        ("OMP_PROC_BIND", "spread"),
    ],
)
def test_spawn_rejects_changed_startup_settings(
    startup: None, monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    cpu_placement.configure_cpu_placement()
    monkeypatch.setattr(cpu_placement, "_configured_placement", None)
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match="inherited topology"):
        cpu_placement.configure_cpu_placement()
    assert cpu_placement.get_configured_placement() is None
    assert os.environ[key] == value


def test_spawn_rejects_changed_affinity(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    cpu_placement.configure_cpu_placement()
    monkeypatch.setattr(cpu_placement, "_configured_placement", None)
    monkeypatch.setattr(cpu_placement.os, "sched_getaffinity", lambda _: set(range(8)))
    with pytest.raises(ValueError, match="allowed CPUs"):
        cpu_placement.configure_cpu_placement()


def test_spawn_still_rejects_additional_explicit_policy(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    cpu_placement.configure_cpu_placement()
    monkeypatch.setattr(cpu_placement, "_configured_placement", None)
    monkeypatch.setenv("OMP_DYNAMIC", "TRUE")
    with pytest.raises(ValueError, match="explicit settings"):
        cpu_placement.configure_cpu_placement()
