# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest

from motrix_rl import cpu_scheduling as scheduling


@pytest.mark.parametrize("requested,expected", [(None, "default"), ("auto", "default"), ("topology", "topology")])
def test_launcher_request_precedence(monkeypatch, requested, expected) -> None:
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT", "default")
    assert scheduling.resolve_cpu_scheduling(requested).placement == expected
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT", "invalid")
    with pytest.raises(ValueError, match="unsupported CPU placement"):
        scheduling.resolve_cpu_scheduling()
    assert scheduling.resolve_cpu_scheduling("default").placement == "default"


def test_default_cannot_silently_disable_initialized_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    placement = scheduling.CpuPlacement(0, (1,), (0, 1))
    monkeypatch.setattr(scheduling, "_configured_placement", placement)
    with pytest.raises(RuntimeError, match="fresh process"):
        scheduling.initialize_cpu_scheduling(scheduling.CpuSchedulingCfg(placement="default"))


def test_implicit_config_is_auto_not_an_environment_request(monkeypatch: pytest.MonkeyPatch) -> None:
    placement = scheduling.CpuPlacement(0, tuple(range(1, 32)), tuple(range(64)))
    monkeypatch.setattr(scheduling, "_configured_placement", placement)
    monkeypatch.setenv("MOTRIX_CPU_PLACEMENT", "default")
    monkeypatch.setenv("MOTRIX_CPU_COMPILE_WRAPPER", "1")
    assert scheduling.initialize_cpu_scheduling() is placement


def test_auto_enables_manager_wrapper_without_affecting_gpu_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    placement = scheduling.CpuPlacement(0, tuple(range(1, 32)), tuple(range(64)))
    monkeypatch.setattr(scheduling, "_configured_placement", placement)
    monkeypatch.delenv("MOTRIX_CPU_PLACEMENT", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CPP_WRAPPER", raising=False)
    monkeypatch.setenv("MOTRIX_CPU_COMPILE_WRAPPER", "1")
    assert scheduling.initialize_cpu_scheduling() is placement
    assert scheduling.os.environ["MOTRIX_CPU_COMPILE_WRAPPER"] == "1"
    assert "TORCHINDUCTOR_CPP_WRAPPER" not in scheduling.os.environ


@pytest.mark.parametrize("reason", ["small", "missing", "override", "late"])
def test_auto_preserves_existing_runtime_when_inapplicable(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    monkeypatch.setattr(scheduling, "_configured_placement", None)
    monkeypatch.setattr(scheduling.sys, "platform", "linux")
    monkeypatch.delenv("MOTRIX_CPU_PLACEMENT", raising=False)
    for key in scheduling._OVERRIDE_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delitem(scheduling.sys.modules, "torch", raising=False)
    monkeypatch.delitem(scheduling.sys.modules, "motrixsim", raising=False)
    if reason == "override":
        monkeypatch.setenv("OMP_NUM_THREADS", "12")
    elif reason == "late":
        monkeypatch.setitem(scheduling.sys.modules, "torch", None)
    else:

        def unavailable(allowed):
            raise (ValueError("not enough cores") if reason == "small" else RuntimeError("no topology"))

        monkeypatch.setattr(scheduling, "select_cpu_placement", unavailable)
    monkeypatch.setattr(scheduling, "_apply_cpu_placement", lambda placement: pytest.fail("must retain caller policy"))
    assert scheduling.initialize_cpu_scheduling() is None
    if reason == "override":
        assert scheduling.os.environ["OMP_NUM_THREADS"] == "12"
