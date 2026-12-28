# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Host accessors for manager-owned raw-action history."""

import numpy as np
import pytest
import torch

from motrix_env_core.manager.actions import ActionHistory
from motrix_env_core.manager.kernel_data import validate_kernel_data


@pytest.mark.parametrize("ptr", [0, 1, 2])
def test_action_history_accessors_return_current_and_previous_rows(ptr: int) -> None:
    queue = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
    state = validate_kernel_data(
        ActionHistory(
            action_queue=torch.from_numpy(queue),
            action_ptr=torch.from_numpy(np.asarray([ptr], dtype=np.int64)),
        ),
        context="action history test",
    )
    history = state.action_queue.numpy().copy()
    pointer = state.action_ptr.numpy().copy()

    current = state.current()
    previous = state.previous()

    np.testing.assert_array_equal(current.numpy(), history[:, ptr])
    np.testing.assert_array_equal(previous.numpy(), history[:, (ptr - 1) % 3])
    assert tuple(current.shape) == tuple(previous.shape) == (2, 3)
    np.testing.assert_array_equal(state.action_queue.numpy(), history)
    np.testing.assert_array_equal(state.action_ptr.numpy(), pointer)

    # Accessors gather rows without mutating or aliasing history storage.
    current[0, 0] = -1.0
    assert state.action_queue[0, ptr, 0] == history[0, ptr, 0]


def test_action_history_accessors_follow_cursor_changes() -> None:
    state = ActionHistory(
        action_queue=torch.from_numpy(np.arange(12, dtype=np.float32).reshape(2, 2, 3)),
        action_ptr=torch.zeros(1, dtype=torch.int64),
    )
    initial_current = state.current().clone()
    initial_previous = state.previous().clone()
    state.action_ptr[0] = 1

    np.testing.assert_array_equal(state.current().numpy(), initial_previous.numpy())
    np.testing.assert_array_equal(state.previous().numpy(), initial_current.numpy())
