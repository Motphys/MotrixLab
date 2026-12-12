# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Placement startup never overwrites caller-owned policy."""

import os
import sys

import pytest

import motrix_rl.cpu_scheduling as cpu_placement
from motrix_rl.cpu_scheduling import CpuPlacement


@pytest.mark.parametrize("role", ["collector", "benchmark"])
def test_unified_startup_configures_policy_and_is_reusable(startup, monkeypatch, role):
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    first = cpu_placement.initialize_cpu_scheduling(role=role, placement="topology")
    assert first is not None
    assert cpu_placement.initialize_cpu_scheduling(role=role, placement="topology") is first
    assert os.environ["OMP_PLACES"] == first.omp_places
    assert os.environ["OMP_WAIT_POLICY"] == "ACTIVE"


def test_trainer_startup_does_not_configure_collector_pool(startup, monkeypatch):
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT", "topology")
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    assert cpu_placement.initialize_cpu_scheduling(role="trainer") is None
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


@pytest.mark.parametrize("mode", [None, "", "off", "TOPOLOGY"])
def test_environment_requires_exact_opt_in(startup: None, monkeypatch: pytest.MonkeyPatch, mode: str | None) -> None:
    if mode is not None:
        monkeypatch.setenv("MOTRIX_CPU_PLACEMENT", mode)
    monkeypatch.setitem(sys.modules, "torch", None)
    assert cpu_placement.configure_from_environment() is None
    assert "OMP_NUM_THREADS" not in os.environ


def test_environment_entry_reuses_explicit_startup_record(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    placement = cpu_placement.configure_cpu_placement()
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT", "topology")
    # An environment may be built after Torch import. Reconfiguration would fail.
    monkeypatch.setitem(sys.modules, "torch", None)
    assert cpu_placement.configure_from_environment() is placement
    assert cpu_placement.configure_from_environment() is placement


def test_environment_entry_configures_once(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT", "topology")
    placement = cpu_placement.configure_from_environment()
    assert placement is not None
    assert os.environ["OMP_PLACES"] == placement.omp_places
    monkeypatch.setitem(sys.modules, "torch", None)
    assert cpu_placement.configure_from_environment() is placement


def test_environment_does_not_infer_startup_record_from_omp_settings(
    startup: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT", "topology")
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    with pytest.raises(ValueError, match="explicit settings"):
        cpu_placement.configure_from_environment()


def test_spawn_adopts_verified_inherited_policy(startup: None, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cpu_placement.get_configured_placement() is None
    parent = cpu_placement.configure_cpu_placement()
    assert os.environ["MOTRIX_CPU_PLACEMENT_CONFIGURED"] == "1"
    inherited = dict(os.environ)
    # Model a fresh interpreter inheriting startup variables, not Python state.
    monkeypatch.setattr(cpu_placement, "_configured_placement", None)
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT", "topology")
    child = cpu_placement.configure_from_environment()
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
