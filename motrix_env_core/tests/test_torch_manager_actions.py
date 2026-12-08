# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Action history and delayed targets on the live manager action term."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from motrix_env_core.mdp.action import JointPositionActionState, JointPositionActionTerm


def _make_term(width: int, delayed: bool) -> JointPositionActionTerm:
    num_envs, num_actions = width + 1, 3
    queue = torch.arange(num_envs * width * num_actions, dtype=torch.float32).reshape(num_envs, width, num_actions) / 8
    state = JointPositionActionState(
        action_queue=queue,
        action_ptr=torch.tensor([width - 1]),
        default_angles=torch.tensor([0.25, -2.0, 0.75]),
        joint_lower=torch.full((num_actions,), -torch.inf),
        joint_upper=torch.full((num_actions,), torch.inf),
        action_scales=torch.tensor([0.5, 2.0, 0.0]),
        delay_steps=torch.arange(num_envs) % width if delayed else torch.zeros(num_envs, dtype=torch.int64),
        delay_lo=width - 1 if delayed else 0,
        delay_hi=width - 1 if delayed else 0,
    )
    return JointPositionActionTerm(gym.spaces.Box(-np.inf, np.inf, shape=(num_actions,)), state)


def _check_process(width: int, delayed: bool, compiled: bool) -> None:
    term = _make_term(width, delayed)
    state = term.state
    process = torch.compile(term.process, backend="inductor", fullgraph=True) if compiled else term.process
    history = state.action_queue.clone()
    lanes = torch.arange(history.shape[0])
    generator = torch.Generator().manual_seed(17)

    for step in range(2 * width + 1):
        actions = torch.rand(state.current().shape, generator=generator)
        slot = step % width
        history[:, slot] = actions
        delayed_actions = history[lanes, (slot - state.delay_steps) % width]
        expected = state.default_angles + delayed_actions * state.action_scales

        torch.testing.assert_close(process(actions), expected)
        torch.testing.assert_close(state.current(), actions)
        torch.testing.assert_close(state.previous(), history[:, (slot - 1) % width])
        torch.testing.assert_close(state.action_queue, history)
        torch.testing.assert_close(state.action_ptr, torch.tensor([slot]))


@pytest.mark.parametrize("width", [2, 5])
@pytest.mark.parametrize("delayed", [False, True])
def test_joint_position_action_history_and_targets(width: int, delayed: bool) -> None:
    _check_process(width, delayed, compiled=False)


@pytest.mark.slow
@pytest.mark.parametrize("delayed", [False, True])
def test_joint_position_action_compiles_fullgraph(delayed: bool) -> None:
    _check_process(4, delayed, compiled=True)


def test_reset_action_history_and_delays_are_lane_local() -> None:
    term = _make_term(4, True)
    state = term.state
    selected = torch.tensor([1, 3])
    remaining = torch.tensor([0, 2, 4])
    history = state.action_queue.clone()
    pointer = state.action_ptr.clone()
    delays = state.delay_steps.clone()

    term.reset(selected)

    torch.testing.assert_close(state.action_queue[selected], torch.zeros_like(history[selected]))
    torch.testing.assert_close(state.action_queue[remaining], history[remaining])
    torch.testing.assert_close(state.action_ptr, pointer)
    torch.testing.assert_close(state.delay_steps[selected], torch.full_like(selected, state.delay_lo))
    torch.testing.assert_close(state.delay_steps[remaining], delays[remaining])
