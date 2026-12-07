# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Fused critic preparation preserves bootstrap, temporal order and state ownership."""

import pytest
import torch
from _helpers import make_toy_task
from motrix_rl_supermimic.config import AgentCfg, SuperMimicCfg, TrainerCfg
from motrix_rl_supermimic.learner import Learner, _lambda_returns


@pytest.mark.parametrize("lam", [0.0, 0.7, 1.0])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")],
        ),
    ],
)
def test_compiled_lambda_returns_match_explicit_bootstrap(lam: float, device: str) -> None:
    rewards = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
    done = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    values = torch.tensor([[10.0, 20.0], [11.0, 21.0], [12.0, 22.0], [13.0, 23.0]])
    rewards, done, values = (value.to(device) for value in (rewards, done, values))
    saved = values.clone()
    compiled = torch.compile(
        _lambda_returns, backend="inductor" if device == "cuda" else "aot_eager", fullgraph=True, dynamic=False
    )
    with torch.no_grad():
        last = rewards[2] + 0.9 * (1 - done[2]) * values[3]
        middle = rewards[1] + 0.9 * (1 - done[1]) * ((1 - lam) * values[2] + lam * last)
        first = rewards[0] + 0.9 * (1 - done[0]) * ((1 - lam) * values[1] + lam * middle)
        expected = torch.stack((first, middle, last)).flatten()
        actual = compiled(rewards, done, values, 0.9, lam)
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad
    assert torch.equal(values, saved)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")],
        ),
    ],
)
def test_compiled_critic_features_preserve_values_and_normalizers(tmp_path, device: str) -> None:
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=8, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            amp="none",
            compile_wm_norms=False,
            compile_actor_kernel=device == "cuda",
            compile_wm_kernel=False,
            cuda_graph_wm_loss=False,
            cuda_graph_actor_loss=device == "cuda",
            cuda_graph_critic_step=False,
            overlap_wm=False,
        ),
    )
    learner = Learner(cfg, make_toy_task(device), 3, 0.01, device, tmp_path)
    state = torch.randn(6, learner.task.world_state.size, device=device)
    frame = torch.zeros(6, dtype=torch.long, device=device)
    context = torch.zeros(6, learner.task.world_context.size, device=device)
    goal = torch.randn(6, learner.goal_dim, device=device)
    original = [value.clone() for value in learner.critic.norm.buffers()]
    with torch.no_grad():
        expected = Learner.critic_input(learner, state, frame, context, goal)
        if device == "cpu":
            call = torch.compile(learner.critic_input, backend="aot_eager", fullgraph=True, dynamic=False)
        else:
            call = learner.critic_input
        actual = call(state, frame, context, goal)
    torch.testing.assert_close(actual, expected)
    assert all(torch.equal(value, saved) for value, saved in zip(learner.critic.norm.buffers(), original, strict=True))
