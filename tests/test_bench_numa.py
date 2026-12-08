# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from motrix_rl import numa


def test_parse_sparse_id_list():
    assert numa.parse_cpulist("0-2,5,8-9\n") == [0, 1, 2, 5, 8, 9]


def test_successful_memory_policy_uses_valid_node_zero_mask(monkeypatch):
    requests = []

    class SetPolicy:
        def __call__(self, policy, mask, maxnode):
            requests.append((policy, mask[0], maxnode))
            return 0

    class Library:
        set_mempolicy = SetPolicy()

    monkeypatch.setattr(numa.ctypes.util, "find_library", lambda name: "libnuma.so.1")
    monkeypatch.setattr(numa.ctypes, "CDLL", lambda *args, **kwargs: Library())
    assert numa.apply_memory_policy(0, "test")
    policy, mask, maxnode = requests[0]
    assert policy == 2
    assert mask == 1
    # Linux rejects maxnode=1 for node 0; include sufficient mask capacity.
    assert maxnode > 1


def test_failed_memory_syscall_is_not_reported_successful(monkeypatch, caplog):
    class SetPolicy:
        def __call__(self, policy, mask, maxnode):
            numa.ctypes.set_errno(1)
            return -1

    class Library:
        set_mempolicy = SetPolicy()

    monkeypatch.setattr(numa.ctypes.util, "find_library", lambda name: "libnuma.so.1")
    monkeypatch.setattr(numa.ctypes, "CDLL", lambda *args, **kwargs: Library())
    assert not numa.apply_memory_policy(0, "test")
    assert "Operation not permitted" in caplog.text
