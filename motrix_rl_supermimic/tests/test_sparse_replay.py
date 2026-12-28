# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Replay preserves real collector time without storing rejected transitions."""

import pytest
import torch
from motrix_rl_supermimic.replay import ReplayBuffer, transition_schema
from motrix_rl_supermimic.transitions import Transitions


def _transitions(step: int, count: int = 1, *, done: bool = False) -> Transitions:
    values = {
        field.name: torch.zeros((count,) + field.per_env_shape, dtype=field.dtype)
        for field in transition_schema(state_dim=2, context_dim=1, action_dim=1).fields
    }
    for key in ("s", "s1", "a", "xi"):
        values[key].fill_(step + 1)
    values["ep_step"].fill_(step)
    values["f"].fill_(step)
    values["done"].fill_(done)
    return Transitions.from_dict(values)


def _buffer(capacity: int = 4, envs: int = 1) -> ReplayBuffer:
    return ReplayBuffer(capacity, envs, state_dim=2, context_dim=1, action_dim=1)


@pytest.mark.parametrize("terminal,hole,expected", [(1, None, [1, 1, 0, 0]), (None, 1, [1, 0, 0, 0])])
def test_windows_keep_terminal_target_but_stop_at_missing_time(terminal, hole, expected) -> None:
    replay = _buffer()
    for step in range(4):
        if step == hole:
            replay.add(_transitions(step, 0), env_ids=torch.empty(0, dtype=torch.long))
        else:
            replay.add(_transitions(step, done=step == terminal))
    windows = replay.sample_windows(8, 4)
    torch.testing.assert_close(windows["mask"], torch.tensor([expected] * 8, dtype=torch.float32))
    if terminal is not None:
        torch.testing.assert_close(windows["s1"][:, terminal], torch.full((8, 2), terminal + 1.0))
    invalid = ~windows["mask"].bool()
    for key in ("s", "s1"):
        torch.testing.assert_close(windows[key][invalid], torch.ones_like(windows[key][invalid]))
    for key in ("a", "xi"):
        torch.testing.assert_close(windows[key][invalid], torch.zeros_like(windows[key][invalid]))
    assert not replay.data["done"][0, 0]


def test_compact_rows_never_store_collector_rejected_nan_or_inf() -> None:
    replay = _buffer(envs=3)
    raw = _transitions(0, 3).to_dict()
    for key in ("s", "s1", "a", "xi", "r"):
        raw[key][0] = float("nan")
        raw[key][2] = float("inf")
    env_ids = torch.tensor([1])
    replay.add(Transitions.from_dict({key: value[env_ids] for key, value in raw.items()}), env_ids=env_ids)
    assert replay.num_samples == 1
    assert replay.occupied[0].tolist() == [False, True, False]
    assert all(bool(torch.isfinite(value).all()) for value in replay.data.values())
    windows = replay.sample_windows(32, 1)
    torch.testing.assert_close(windows["s"], torch.ones(32, 1, 2))
    start, _ = replay.sample_starts(32, 3)
    torch.testing.assert_close(start["s"], torch.ones(32, 2))


def test_missing_environment_in_middle_breaks_history_even_when_ep_steps_match() -> None:
    replay = _buffer(envs=2)
    replay.add(_transitions(0, 2))
    replay.add(_transitions(1), env_ids=torch.tensor([1]))
    replay.add(_transitions(2, 2))
    starts, history = replay.sample_starts(64, 3, valid_frames=lambda f: f == 2)
    # Only environment 1 has all required physical history rows.
    torch.testing.assert_close(starts["f"], torch.full((64,), 2, dtype=torch.long))
    torch.testing.assert_close(history["f"], torch.tensor([[0, 1, 2]]).expand(64, -1))
    replay = _buffer()
    replay.add(_transitions(0))
    replay.add(_transitions(1, 0), env_ids=torch.empty(0, dtype=torch.long))
    replay.add(_transitions(2))
    with pytest.raises(RuntimeError, match="complete observation history prefix"):
        replay.sample_starts(1, 3, valid_frames=lambda f: f == 2)


def test_reset_after_hole_repeats_only_new_episode_prefix() -> None:
    replay = _buffer()
    replay.add(_transitions(8))
    replay.add(_transitions(9, 0), env_ids=torch.empty(0, dtype=torch.long))
    replay.add(_transitions(0))
    start, history = replay.sample_starts(16, 4, valid_frames=lambda f: f == 0)
    torch.testing.assert_close(history["s"], start["s"][:, None].expand(16, 4, 2))
    assert not replay.data["done"][0, 0]


def test_empty_time_rows_advance_and_evict_old_occupancy() -> None:
    replay = _buffer(2, 2)
    replay.add(_transitions(0, 2))
    replay.add(_transitions(1), env_ids=torch.tensor([1]))
    assert replay.window_start_count(2) == 2
    replay.add(_transitions(2, 0), env_ids=torch.empty(0, dtype=torch.long))
    assert replay.size == 2 and replay.ptr == 1
    assert replay.num_samples == replay.window_start_count(2) == 1
    assert not bool(replay.occupied[0].any())
    assert all(not bool(value[0].any()) for value in replay.data.values())
    replay.add(_transitions(3, 0), env_ids=torch.empty(0, dtype=torch.long))
    assert replay.num_samples == replay.window_start_count(1) == 0
    with pytest.raises(RuntimeError, match="no occupied starts"):
        replay.sample_windows(8, 1)
    with pytest.raises(RuntimeError, match="no occupied imagination starts"):
        replay.sample_starts(8, 1)


def test_only_recent_occupied_rows_cannot_start_long_window() -> None:
    replay = _buffer()
    for step in range(3):
        replay.add(_transitions(step, 0), env_ids=torch.empty(0, dtype=torch.long))
    replay.add(_transitions(0))
    assert replay.num_samples == 1
    assert replay.window_start_count(2) == 0
    with pytest.raises(RuntimeError, match="no occupied starts"):
        replay.sample_windows(8, 2)
