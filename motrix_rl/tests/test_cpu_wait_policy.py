# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import os

import pytest

from motrix_rl.cpu_scheduling import apply_default_wait_policy


@pytest.mark.parametrize("wait,spin,expected", [(None, None, "10000"), (None, "0", "0"), ("ACTIVE", None, None)])
def test_default_wait_policy_preserves_explicit_settings(monkeypatch, wait, spin, expected):
    for key, value in (("OMP_WAIT_POLICY", wait), ("GOMP_SPINCOUNT", spin)):
        monkeypatch.delenv(key, raising=False)
        if value is not None:
            monkeypatch.setenv(key, value)
    apply_default_wait_policy()
    assert os.environ["OMP_WAIT_POLICY"] == (wait or "PASSIVE")
    assert os.environ.get("GOMP_SPINCOUNT") == expected
