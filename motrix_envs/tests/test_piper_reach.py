# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import torch

from motrix_env_core import registry


def test_piper_reach_training_observations_survive_partial_reset() -> None:
    env = registry.make("piper-reach", num_envs=4, seed=41, headless=True)
    with env.device_context():
        initial = env.reset().obs.policy.clone()
        empty_ids = torch.empty(0, dtype=torch.long, device=env.device)
        torch.testing.assert_close(env.reset(empty_ids).obs.policy, initial)
        obs = env.reset(torch.tensor([1, 3], device=env.device)).obs.policy
        torch.testing.assert_close(obs[[0, 2]], initial[[0, 2]])
        assert torch.any(obs[[1, 3]] != initial[[1, 3]], dim=-1).all()

        state = env.step(torch.zeros((env.num_envs, *env.action_space.shape), device=env.device))
        assert state.obs.policy.shape == initial.shape
        assert torch.isfinite(state.obs.policy).all()
        assert torch.isfinite(state.reward).all()
