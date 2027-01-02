# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Stateful APPO playback that maintains the GRU memory across steps and resets."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from motrix_rl_appo.config import AppoCfg, NetworkCfg
from motrix_rl_appo.networks import build_actor

from motrix_env_core.observations import EnvObs
from motrix_env_core.rl.env import ArrayEnvState, ArrayRLEnv
from motrix_rl.contracts import TrainerContext
from motrix_rl_appo import trainer


def test_gru_play_resets_only_restarted_lanes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = AppoCfg(actor=NetworkCfg(hidden_dims=[8], gru_hidden_dim=5), device="cpu")
    actor = build_actor(cfg.actor, 3, 2).eval()
    path = tmp_path / "actor.pt"
    torch.save({"learner": {"actor": actor.state_dict()}}, path)
    env = Mock(spec=ArrayRLEnv, device=torch.device("cpu"), num_envs=4)
    env.device_context.return_value = torch.device("cpu")
    env.cfg.ctrl_dt = 0.0
    ctx = Mock(spec=TrainerContext, rl_cfg=cfg, play_num_envs=4, render=None, seed=1)
    ctx.resolve_env.return_value.make.return_value = env
    monkeypatch.setattr(trainer, "collector_metadata", lambda env: Mock(obs_dim=3, action_dim=2))
    renderer = Mock(is_closed=False)
    monkeypatch.setattr(trainer, "create_renderer", lambda env, config: renderer)
    obs = torch.ones(4, 3)
    env.state = ArrayEnvState(
        obs=EnvObs({"policy": obs}),
        reward=torch.zeros(4),
        terminated=torch.zeros(4, dtype=torch.bool),
        truncated=torch.zeros(4, dtype=torch.bool),
        episode_steps=torch.zeros(4, dtype=torch.long),
    )
    env.reset.return_value = env.state
    actions = []

    def step(action: torch.Tensor) -> ArrayEnvState:
        actions.append(action.clone())
        env.state.episode_steps.add_(1)
        if len(actions) == 2:
            env.state.terminated[0] = True
            env.state.truncated[1] = True
            env.state.episode_steps[:2] = 0
        return env.state

    def render() -> None:
        if len(actions) == 2:
            # Manual reset publishes a fresh observation without a terminal flag.
            env.state.episode_steps[2] = 0
            updated = obs.clone()
            updated[2] = -1
            env.state = env.state.replace(obs=EnvObs({"policy": updated}))
        renderer.is_closed = len(actions) == 3

    env.step.side_effect = step
    renderer.render.side_effect = render
    trainer.AppoTrainer(context=ctx).play(str(path))
    hidden = torch.zeros(4, 5)
    first, hidden = actor.mean_step(obs, hidden)
    second, hidden = actor.mean_step(obs, hidden)
    hidden = hidden.clone()
    hidden[:3] = 0
    third, _ = actor.mean_step(env.state.obs.policy, hidden)
    torch.testing.assert_close(torch.stack(actions), torch.stack((first, second, third)))
