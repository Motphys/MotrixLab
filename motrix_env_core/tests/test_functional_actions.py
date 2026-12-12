# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Functional action callbacks share native action history and binding semantics."""

from collections.abc import Mapping

import gymnasium as gym
import pytest
import torch

from motrix_env_core.manager.actions import FuncActionTerm


def _process(actions: torch.Tensor, sim: Mapping[str, torch.Tensor]) -> None:
    sim["ctrl"].copy_(actions * sim["scale"])


def _reset(env_ids: torch.Tensor, sim: Mapping[str, torch.Tensor]) -> None:
    sim["ctrl"][env_ids] = -1.0


def _space(sim: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
    return gym.spaces.Box(-1.0, 1.0, (sim["scale"].numel(),))


def test_functional_callbacks_use_bound_inputs_and_lane_local_reset() -> None:
    term = FuncActionTerm(process=_process, reset=_reset, action_space=_space)
    sim = {"scale": torch.tensor([2.0, 3.0]), "ctrl": torch.zeros(3, 2)}
    term._bind(sim, 3, 17)
    assert term.action_space.shape == (2,)
    term.reset(torch.arange(3))
    actions = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    term.process_actions(actions)
    torch.testing.assert_close(sim["ctrl"], actions * sim["scale"])
    term.process_actions(actions + 1)
    torch.testing.assert_close(sim["ctrl"], (actions + 1) * sim["scale"])
    torch.testing.assert_close(term.state.current(), actions + 1)
    torch.testing.assert_close(term.state.previous(), actions)
    history = term.state.action_queue.clone()
    pointer = term.state.action_ptr.clone()
    term.reset(torch.tensor([1]))
    torch.testing.assert_close(sim["ctrl"][1], torch.full((2,), -1.0))
    torch.testing.assert_close(term.state.action_queue[[0, 2]], history[[0, 2]])
    torch.testing.assert_close(term.state.action_queue[1], torch.zeros_like(history[1]))
    torch.testing.assert_close(term.state.action_ptr, pointer)


def test_functional_action_static_space_and_optional_reset() -> None:
    term = FuncActionTerm(process=_process, action_space=gym.spaces.Box(-1.0, 1.0, (1,)))
    term._bind({"scale": torch.tensor([2.0]), "ctrl": torch.zeros(2, 1)}, 2, 17)
    term.process_actions(torch.ones(2, 1))
    term.reset(torch.tensor([0]))
    torch.testing.assert_close(term.sim["ctrl"], torch.full((2, 1), 2.0))
    torch.testing.assert_close(term.state.current(), torch.tensor([[0.0], [1.0]]))


@pytest.mark.slow
def test_functional_action_process_compiles_fullgraph() -> None:
    term = FuncActionTerm(process=_process, action_space=_space)
    term._bind({"scale": torch.tensor([2.0]), "ctrl": torch.zeros(2, 1)}, 2, 17)
    process = torch.compile(term.process_actions, backend="inductor", fullgraph=True)
    process(torch.tensor([[0.25], [0.75]]))
    torch.testing.assert_close(term.sim["ctrl"], torch.tensor([[0.5], [1.5]]))
    torch.testing.assert_close(term.state.current(), torch.tensor([[0.25], [0.75]]))


@pytest.mark.parametrize("callback", ["process", "reset", "action_space"])
def test_functional_action_rejects_invalid_callback_signatures(callback: str) -> None:
    def invalid(value: torch.Tensor) -> None:
        pass

    kwargs = {"process": _process, "reset": _reset, "action_space": _space}
    kwargs[callback] = invalid
    with pytest.raises(TypeError, match=f"FuncActionTerm.{callback}"):
        FuncActionTerm(**kwargs)


def test_process_writes_once_per_control_without_mutating_borrowed_actions() -> None:
    seen: list[torch.Tensor] = []

    def process(actions: torch.Tensor, sim: Mapping[str, torch.Tensor]) -> None:
        seen.append(actions)
        sim["ctrl"].copy_(actions * 3)

    term = FuncActionTerm(action_space=gym.spaces.Box(-1.0, 1.0, (1,)), process=process)
    term._bind({"ctrl": torch.zeros(2, 1)}, 2, 17)
    first = torch.ones(2, 1)
    second = torch.full((2, 1), 2.0)
    for actions in (first, second):
        original = actions.clone()
        term.process_actions(actions)
        torch.testing.assert_close(actions, original)
        torch.testing.assert_close(term.sim["ctrl"], original * 3)
    assert len(seen) == 2
    assert seen[0] is first
    assert seen[1] is second
    torch.testing.assert_close(term.state.current(), second)
    torch.testing.assert_close(term.state.previous(), first)
