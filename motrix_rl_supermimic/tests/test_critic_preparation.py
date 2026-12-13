# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Fused critic preparation preserves bootstrap, temporal order and state ownership."""

import copy
from pathlib import Path

import pytest
import torch
from _helpers import ReferenceContextCfg, make_toy_task
from _supermimic_toy import ToyEnvCfg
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


@pytest.mark.parametrize("cache_features", [False, True])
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
def test_compiled_critic_preparation_matches_eager_updates(tmp_path: Path, device: str, cache_features: bool) -> None:
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=8, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            horizon=3,
            pi_batch=2,
            buffer_steps=2,
            gamma=0.9,
            lam=0.7,
            cache_critic_features=cache_features,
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
    task = make_toy_task(device, cfg=ToyEnvCfg(world_model_context={"reference": ReferenceContextCfg()}))
    learner = Learner(cfg, task, 2, 0.01, device, tmp_path, seed=171)
    norm = learner.critic.norm
    norm.mean.fill_(0.3)
    norm.var.fill_(0.7)
    norm.count.fill_(5)
    # The second batch crosses the cap and is accepted whole; the third freezes.
    norm.max_count = 17
    reference = copy.deepcopy(learner.critic)
    buffers = tuple(norm.buffers())
    borrowed = tuple(buffer.view_as(buffer) for buffer in buffers)
    pointers = tuple(buffer.data_ptr() for buffer in buffers)
    # CUDA exercises the bound method installed by compile_actor_kernel; CPU
    # checks the same full-graph boundary without requiring accelerator hardware.
    prepare = learner._prepare_critic
    if device == "cpu":
        prepare = torch.compile(prepare, backend="aot_eager", fullgraph=True, dynamic=False)
    generator = torch.Generator(device=device).manual_seed(932)
    rows = (cfg.trainer.horizon + 1) * cfg.trainer.pi_batch
    for iteration in range(3):
        # A compiled preparation must read live critic parameters on every call.
        with torch.no_grad():
            for parameter, expected_parameter in zip(learner.critic.parameters(), reference.parameters(), strict=True):
                parameter.add_(0.05)
                expected_parameter.add_(0.05)
        state = torch.randn(rows, learner.task.world_state.size, device=device, generator=generator) + iteration
        state.requires_grad_()
        frame = torch.arange(rows, device=device) + iteration
        context = torch.randn(
            rows, learner.task.world_context.size, device=device, generator=generator, requires_grad=True
        )
        goal = torch.randn(rows, learner.goal_dim, device=device, generator=generator, requires_grad=True)
        rewards = torch.randn(3, 2, device=device, generator=generator, requires_grad=True)
        # Include both hard and soft terminations, including the final bootstrap.
        terminations = torch.tensor([[0.0, 0.2], [1.0, 0.0], [0.0, 1.0]], device=device, requires_grad=True)
        inputs = (state, frame, context, goal, rewards, terminations)
        saved = tuple(value.detach().clone() for value in inputs)
        with torch.no_grad():
            all_features = Learner.critic_input(learner, state, frame, context, goal).view(4, 2, -1)
            # Original eager sequence: include bootstrap samples in statistics,
            # update once, then evaluate all values using the updated statistics.
            reference.norm.update(all_features)
            values = reference(all_features)
            last = rewards[2] + 0.9 * (1 - terminations[2]) * values[3]
            middle = rewards[1] + 0.9 * (1 - terminations[1]) * (0.3 * values[2] + 0.7 * last)
            first = rewards[0] + 0.9 * (1 - terminations[0]) * (0.3 * values[1] + 0.7 * middle)
            expected_targets = torch.stack((first, middle, last)).flatten()
            expected_features = all_features[:-1].flatten(0, 1)
            expected_normalized = reference.norm(expected_features)
        # Do not wrap this call in no_grad: preparation owns detachment even
        # when imagination inputs still carry their actor autograd history.
        features, targets, normalized = prepare(*inputs)
        torch.testing.assert_close(features, expected_features)
        torch.testing.assert_close(targets, expected_targets, rtol=2e-5, atol=2e-6)
        if cache_features:
            assert normalized is not None
            torch.testing.assert_close(normalized, expected_normalized, rtol=2e-5, atol=2e-6)
        else:
            assert normalized is None
        for output in (features, targets, normalized):
            if output is not None:
                assert not output.requires_grad
                assert output.grad_fn is None
        assert all(parameter.grad is None for parameter in learner.critic.parameters())
        for value, original in zip(inputs, saved, strict=True):
            torch.testing.assert_close(value, original, rtol=0, atol=0)
            assert value.grad is None
        for current, original, view, expected in zip(
            norm.buffers(), buffers, borrowed, reference.norm.buffers(), strict=True
        ):
            assert current is original
            torch.testing.assert_close(current, expected, rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(view, expected, rtol=2e-5, atol=2e-6)
        assert tuple(buffer.data_ptr() for buffer in norm.buffers()) == pointers
        assert norm.count.item() == 5 + min(iteration + 1, 2) * rows
