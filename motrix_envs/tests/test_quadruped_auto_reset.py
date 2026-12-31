# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Quadruped observations through the real Manager truncation/reset lifecycle."""

from dataclasses import replace

import pytest
import torch

from motrix_env_core import registry
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("value_linvel_first", [False, True])
def test_auto_reset_clears_only_expired_action_histories(
    noise: bool, value_linvel_first: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.compiler.reset()
    compile_torch = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: compile_torch(fn, backend="eager", fullgraph=True))
    cfg = registry.make_env_config("go2-walk-flat")
    cfg.max_episode_seconds = 2 * cfg.ctrl_dt
    cfg.terminations = {"time_out": cfg.terminations["time_out"]}
    groups = {}
    for name, group in cfg.observations.items():
        terms = {key: replace(term, noise=term.noise if noise else None) for key, term in group.terms.items()}
        if name == "value":
            linear = terms.pop("linear_velocity")
            terms = {"linear_velocity": linear, **terms} if value_linvel_first else {**terms, "linear_velocity": linear}
        groups[name] = replace(group, terms=terms)
    cfg.observations = groups
    env = ManagerBasedRLEnv(cfg, num_envs=3)
    env.reset()
    env.state.episode_steps.copy_(torch.tensor([1, 0, 1]))
    actions = torch.stack([torch.full(env.action_space.shape, value) for value in (0.1, 0.2, 0.3)])
    borrowed_actions = actions.clone()
    state = env.step(actions)
    torch.testing.assert_close(actions, borrowed_actions)

    # The action signal is raw policy history, independent of delayed targets.
    # Policy order is gyro, gravity, joint residual, joint velocity, then actions.
    width = env.action_space.shape[0]
    action_offset = 3 + 3 + width + width
    torch.testing.assert_close(state.obs.policy[[0, 2], action_offset : action_offset + width], torch.zeros(2, width))
    torch.testing.assert_close(state.obs.policy[1, action_offset : action_offset + width], actions[1])
    value_offset = action_offset + (3 if value_linvel_first else 0)
    torch.testing.assert_close(
        state.obs.value[:, value_offset : value_offset + width],
        state.obs.policy[:, action_offset : action_offset + width],
    )
