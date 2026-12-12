# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Manager thread caps work with SMT defaults and explicit caller settings."""

import pytest

import motrix_env_core.manager.compilation as compilation


@pytest.mark.parametrize(
    "num_envs,current,expected",
    [(2048, 96, 8), (4096, 96, 16), (8192, 96, 16), (2048, 4, 4), (2048, 8, 8)],
)
def test_default_cap_does_not_mistake_physical_cores_for_a_caller_override(
    monkeypatch: pytest.MonkeyPatch, num_envs: int, current: int, expected: int
) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(compilation.os, "cpu_count", lambda: 192)
    monkeypatch.setattr(compilation.torch, "get_num_threads", lambda: current)
    updates = []
    monkeypatch.setattr(compilation.torch, "set_num_threads", updates.append)

    compilation.apply_default_thread_cap(num_envs)

    assert updates == ([expected] if expected < current else [])
    monkeypatch.setattr(compilation.torch, "get_num_threads", lambda: updates[-1] if updates else current)
    monkeypatch.delenv("MOTRIX_TORCH_COMPILE_THREADS", raising=False)
    assert compilation.compile_options()["cpp.threads"] == expected


@pytest.mark.parametrize("explicit,expected", [(None, True), ("0", None), ("1", None)])
def test_manager_wrapper_default_does_not_override_global_user_setting(monkeypatch, explicit, expected):
    monkeypatch.setenv("MOTRIX_CPU_COMPILE_WRAPPER", "1")
    monkeypatch.delenv("TORCHINDUCTOR_CPP_WRAPPER", raising=False)
    if explicit is not None:
        monkeypatch.setenv("TORCHINDUCTOR_CPP_WRAPPER", explicit)
    assert compilation.compile_options().get("cpp_wrapper") is expected


def test_explicit_omp_threads_bypasses_the_default_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "32")
    monkeypatch.setattr(compilation.torch, "get_num_threads", lambda: 32)
    updates = []
    monkeypatch.setattr(compilation.torch, "set_num_threads", updates.append)

    compilation.apply_default_thread_cap(2048)

    assert updates == []
