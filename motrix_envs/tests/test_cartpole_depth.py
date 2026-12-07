# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_env_core import registry

pytestmark = pytest.mark.integration


def test_depth_frames_shift_with_20ms_lag_and_refresh_only_reset_rows():
    cfg = registry.make_env_config("cartpole-depth")
    assert cfg.max_episode_seconds == pytest.approx(20.0)
    env = registry.make("cartpole-depth", num_envs=2, seed=42, headless=True)
    initial = env.initialize().obs.policy.clone()
    assert initial.shape == (2, 2, 96, 96)
    assert initial.max() > 0
    assert torch.isfinite(initial).all()
    torch.testing.assert_close(initial[:, 0], initial[:, 1])

    # Step 1 (t=1): backend raycast samples pre-integration pose f0 -> [f0, f0], _prev_frame = f0
    step1 = env.step(torch.tensor([[3.0], [-3.0]])).obs.policy.clone()
    torch.testing.assert_close(step1[:, 0], initial[:, 1])
    torch.testing.assert_close(step1[:, 1], initial[:, 1])

    # Step 2 (t=2): backend samples f1 -> [f0, f1], _prev_frame = f0
    step2 = env.step(torch.tensor([[3.0], [-3.0]])).obs.policy.clone()
    torch.testing.assert_close(step2[:, 0], initial[:, 1])
    assert not torch.equal(step2[:, 0], step2[:, 1])

    # Step 3 (t=3): backend samples f2 -> [f0, f2], _prev_frame = f1
    step3 = env.step(torch.tensor([[3.0], [-3.0]])).obs.policy.clone()
    torch.testing.assert_close(step3[:, 0], initial[:, 1])
    assert not torch.equal(step3[:, 1], step2[:, 1])

    # Step 4 (t=4): backend samples f3 -> [f1, f3] (20 ms lag), while row 0 truncates and resets.
    env.state.episode_steps[0] = cfg.max_episode_steps - 1
    state = env.step(torch.zeros(2, 1))
    assert state.truncated.tolist() == [True, False]
    assert not state.terminated.any()
    torch.testing.assert_close(state.obs.policy[0, 0], state.obs.policy[0, 1])
    torch.testing.assert_close(state.obs.policy[1, 0], step2[1, 1])
    assert state.final_obs is not None
    assert state.final_obs.env_ids.tolist() == [0]
    torch.testing.assert_close(state.final_obs.obs.policy[0, 0], step2[0, 1])

    # Next step after reset: row 0 keeps its new initial frame in channel 0; row 1 shifts to f2.
    step5 = env.step(torch.zeros(2, 1)).obs.policy.clone()
    torch.testing.assert_close(step5[0, 0], state.obs.policy[0, 1])
    torch.testing.assert_close(step5[1, 0], step3[1, 1])


def test_depth_cartpole_reset_stays_within_configured_ranges():
    cfg = registry.make_env_config("cartpole-depth")
    env = registry.make("cartpole-depth", num_envs=32, seed=42, headless=True)
    env.initialize()
    dof_pos = env.sim_data["dof_pos"]
    dof_vel = env.sim_data["dof_vel"]
    assert dof_pos[:, 0].abs().max().item() <= cfg.reset_cart_pos_range + 1e-6
    assert dof_pos[:, 1].abs().max().item() <= cfg.reset_pole_angle_range + 1e-6
    assert dof_vel[:, 0].abs().max().item() <= cfg.reset_cart_vel_range + 1e-6
    assert dof_vel[:, 1].abs().max().item() <= cfg.reset_pole_vel_range + 1e-6


def test_nonfinite_depth_cartpole_state_gets_a_finite_failure_reward(monkeypatch):
    cfg = registry.make_env_config("cartpole-depth")
    env = registry.make("cartpole-depth", num_envs=4, seed=42, headless=True)
    env.initialize()
    execute = env.sim_data.execute

    def inject_invalid_state(env_ids=None):
        execute(env_ids)
        if env_ids is None:
            env.sim_data["dof_pos"][0, 1] = torch.nan
            env.sim_data["dof_vel"][1, 1] = torch.inf
            env.sim_data["dof_pos"][2:] = 0.0
            env.sim_data["dof_vel"][2:] = 0.0
            env.sim_data["dof_pos"][2, 0] = 1.0
            env.sim_data["dof_vel"][2, 1] = 1.0
            env.sim_data["dof_pos"][3, 0] = 0.4

    monkeypatch.setattr(env.sim_data, "execute", inject_invalid_state)
    state = env.step(torch.zeros(4, 1))

    assert state.terminated.tolist() == [True, True, True, False]
    assert not state.truncated.any()
    failure_reward = (1.0 - cfg.failure_penalty) * cfg.ctrl_dt
    torch.testing.assert_close(state.reward[:2], torch.full((2,), failure_reward))
    assert state.reward[2].item() == pytest.approx(
        (1.0 - cfg.failure_penalty - cfg.pole_speed_penalty - cfg.cart_position_penalty) * cfg.ctrl_dt
    )
    assert state.reward[3].item() == pytest.approx((1.0 - cfg.cart_position_penalty * 0.5) * cfg.ctrl_dt)
