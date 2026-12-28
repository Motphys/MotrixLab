# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""CPU-only contracts for authoritative, independently cached readback views."""

import pytest
import torch

from motrix_env_core.sim.effective_parameters import CachedParameterReadProgram, EffectiveParameterCache
from motrix_env_core.sim.read import GeomFrictionQuery, LinkMassQuery, ReadProgram, SimDataQuery
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector


class _Readback:
    def __init__(self) -> None:
        self.values = {
            "mass": torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
            "friction": torch.arange(12, dtype=torch.float32).reshape(4, 1, 3),
        }
        self.calls: list[list[int] | None] = []
        self.fail_next = False

    def program(self) -> "_ReadProgram":
        return _ReadProgram(self)

    def snapshot(self, cache: EffectiveParameterCache) -> CachedParameterReadProgram:
        return CachedParameterReadProgram(self.program(), cache)


class _ReadProgram(ReadProgram):
    def __init__(self, backend: _Readback) -> None:
        self.backend = backend
        self.views = {key: torch.zeros_like(value) for key, value in backend.values.items()}
        self.queries: dict[str, SimDataQuery] = {
            "mass": LinkMassQuery(selection=LinkSelector(entity=None, names=("body",))),
            "friction": GeomFrictionQuery(selection=GeomSelector(entity=None, names=("geom",))),
        }

    @property
    def arena_bytes(self) -> int:
        return sum(value.numel() * value.element_size() for value in self.views.values())

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self.views)

    def query(self, key: str) -> SimDataQuery:
        return self.queries[key]

    def view(self, key: str) -> torch.Tensor:
        return self.views[key]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        self.backend.calls.append(None if env_ids is None else env_ids.tolist())
        for key, values in self.backend.values.items():
            if env_ids is None:
                self.views[key].copy_(values)
            else:
                self.views[key][env_ids] = values[env_ids]
        if self.backend.fail_next:
            self.backend.fail_next = False
            raise RuntimeError("readback failed")


def test_cached_program_delegates_native_views_queries_and_arena() -> None:
    backend = _Readback()
    native = backend.program()
    snapshot = CachedParameterReadProgram(native, EffectiveParameterCache(4))
    assert snapshot.keys == native.keys
    assert snapshot.arena_bytes == native.arena_bytes
    for key in native.keys:
        assert snapshot.query(key) is native.query(key)
        assert snapshot.view(key) is native.view(key)
        assert snapshot[key] is native[key]
    snapshot.execute()
    for key in native.keys:
        assert snapshot[key] is native[key]
        torch.testing.assert_close(snapshot[key], backend.values[key])


def test_snapshot_reads_actual_values_even_when_a_write_is_rejected() -> None:
    backend = _Readback()
    cache = EffectiveParameterCache(4, device="cpu")
    snapshot = backend.snapshot(cache)
    snapshot.execute()

    requested = torch.tensor([[50.0], [-1.0]])
    ids = torch.tensor([1, 3])
    # A fake backend accepts the first write but rejects the negative mass.
    backend.values["mass"][ids[:1]] = requested[:1]
    cache.invalidate(ids)
    snapshot.execute()

    torch.testing.assert_close(snapshot["mass"], torch.tensor([[1.0], [50.0], [3.0], [4.0]]))
    torch.testing.assert_close(snapshot["friction"], backend.values["friction"])
    assert backend.calls == [None, [1, 3]]


def test_clean_rows_are_not_read_again_and_global_invalidation_refreshes() -> None:
    backend = _Readback()
    cache = EffectiveParameterCache(4)
    snapshot = backend.snapshot(cache)
    snapshot.execute()
    original = snapshot["mass"].clone()
    backend.values["mass"].add_(10)

    snapshot.execute()
    snapshot.execute(torch.tensor([3, 0]))
    assert backend.calls == [None]
    torch.testing.assert_close(snapshot["mass"], original)

    cache.invalidate()
    snapshot.execute()
    assert backend.calls == [None, None]
    torch.testing.assert_close(snapshot["mass"], backend.values["mass"])


def test_partial_first_read_preserves_original_row_indices_and_unread_rows() -> None:
    backend = _Readback()
    cache = EffectiveParameterCache(4)
    snapshot = backend.snapshot(cache)
    snapshot.execute(torch.empty(0, dtype=torch.int64))
    assert backend.calls == []

    snapshot.execute(torch.tensor([3, 1]))
    assert backend.calls == [[1, 3]]
    for key in snapshot.keys:
        torch.testing.assert_close(snapshot[key][[1, 3]], backend.values[key][[1, 3]])
        torch.testing.assert_close(snapshot[key][[0, 2]], torch.zeros_like(snapshot[key][[0, 2]]))

    snapshot.execute(torch.tensor([1]))
    snapshot.execute()
    assert backend.calls == [[1, 3], [0, 2]]
    for key in snapshot.keys:
        torch.testing.assert_close(snapshot[key], backend.values[key])


def test_empty_program_does_not_read_or_allocate_parameter_storage() -> None:
    backend = _Readback()
    backend.values.clear()
    snapshot = backend.snapshot(EffectiveParameterCache(4))
    snapshot.execute()
    snapshot.execute(torch.tensor([2]))
    assert snapshot.keys == ()
    assert snapshot.arena_bytes == 0
    assert backend.calls == []


def test_readers_refresh_independently_and_preserve_view_identity() -> None:
    backend = _Readback()
    cache = EffectiveParameterCache(4)
    first, second = backend.snapshot(cache), backend.snapshot(cache)
    views = {key: first[key] for key in first.keys}
    pointers = {key: view.data_ptr() for key, view in views.items()}
    expected_bytes = sum(value.numel() * value.element_size() for value in backend.values.values())
    assert first.arena_bytes == second.arena_bytes == expected_bytes
    first.execute()
    second.execute()
    old_second = {key: second[key].clone() for key in second.keys}

    backend.values["mass"][2] = 99
    cache.invalidate(torch.tensor([2], dtype=torch.int32))
    first.execute()
    for key, view in old_second.items():
        torch.testing.assert_close(second[key], view)
    second.execute()
    assert backend.calls == [None, None, [2], [2]]

    for key, view in views.items():
        assert first[key] is view
        assert view.data_ptr() == pointers[key]
        torch.testing.assert_close(view, backend.values[key])
        torch.testing.assert_close(second[key], backend.values[key])
        assert second[key].data_ptr() != view.data_ptr()
    assert first.arena_bytes == expected_bytes


@pytest.mark.parametrize("initial_read", [True, False])
def test_failed_readback_is_retried_without_another_invalidation(initial_read: bool) -> None:
    backend = _Readback()
    cache = EffectiveParameterCache(4)
    snapshot = backend.snapshot(cache)
    if not initial_read:
        snapshot.execute()
        cache.invalidate(torch.tensor([1, 3]))
    backend.fail_next = True
    with pytest.raises(RuntimeError, match="readback failed"):
        snapshot.execute()
    failed_ids = backend.calls[-1]
    backend.values["mass"].add_(10)
    snapshot.execute()
    assert backend.calls[-2:] == [failed_ids, failed_ids]
    rows = torch.arange(4) if initial_read else torch.tensor([1, 3])
    torch.testing.assert_close(snapshot["mass"][rows], backend.values["mass"][rows])
    call_count = len(backend.calls)
    snapshot.execute()
    assert len(backend.calls) == call_count
