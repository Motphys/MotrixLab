# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_envs.manipulation.rm65_open_cabinet.cfg import ObservationNoiseConfig, RM65OpenCabinetEnvCfg
from motrix_envs.manipulation.rm65_open_cabinet.rm65_open_cabinet import RM65OpenCabinetEnv


@pytest.mark.parametrize("latency_steps", [0, 1], ids=["hold-on-dropout", "one-frame-delay"])
def test_partial_reset_preserves_other_rows_next_handle_sample(latency_steps: int) -> None:
    def rollout(reset_other_row: bool) -> torch.Tensor:
        torch.manual_seed(42)
        noise = ObservationNoiseConfig(latency_steps=latency_steps, dropout_prob=0.0, hold_last_on_dropout=True)
        env = RM65OpenCabinetEnv(RM65OpenCabinetEnvCfg(observation_noise=noise), num_envs=2)
        actions = torch.zeros(2, *env.action_space.shape)
        env.reset()
        assert not env.step(actions).done[1]
        if reset_other_row:
            env.reset(torch.tensor([0]))
        # Both cases must now expose row 1's last control-step measurement,
        # independent of the random draws consumed by resetting row 0.
        if latency_steps == 0:
            env.cfg.observation_noise.dropout_prob = 1.0
        state = env.step(actions)
        assert not state.done[1]
        handle_start = 2 * env.action_space.shape[0]
        return state.obs.policy[1, handle_start : handle_start + 7].clone()

    with torch.random.fork_rng(devices=[]):
        expected = rollout(reset_other_row=False)
        actual = rollout(reset_other_row=True)
    torch.testing.assert_close(actual, expected)
