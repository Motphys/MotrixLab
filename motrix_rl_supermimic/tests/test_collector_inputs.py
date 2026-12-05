# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Endpoint packing ownership and opt-in real CUDA transfer reuse contracts."""

import gymnasium as gym
import numpy as np
import pytest
import torch
from motrix_rl_supermimic.collector_history import CollectorHistory
from motrix_rl_supermimic.collector_inputs import CollectorInputs, pack_cpu_inputs
from motrix_rl_supermimic.networks import Policy

from motrix_env_core.observations import ObservationGroupSpec


def test_cpu_packing_preserves_values_sources_layout_and_rng() -> None:
    staging = torch.empty(4, 9)
    pointer = staging.data_ptr()
    frame = torch.arange(32, dtype=torch.float32).reshape(4, 8)[:, ::2]
    goal = torch.arange(32, dtype=torch.float32).reshape(4, 8)[:, ::2] / 3
    reset = torch.tensor([True, False, True, False])
    originals = (frame.clone(), goal.clone(), reset.clone())
    rng = torch.get_rng_state()
    for _ in range(3):
        pack_cpu_inputs(staging, frame, goal, reset)
        torch.testing.assert_close(staging[:, :4], frame, rtol=0, atol=0)
        torch.testing.assert_close(staging[:, 4:-1], goal, rtol=0, atol=0)
        assert torch.equal(staging[:, -1], reset.float())
        assert staging.data_ptr() == pointer and staging.is_contiguous()
        staging.fill_(-1)
    for source, saved in zip((frame, goal, reset), originals, strict=True):
        assert torch.equal(source, saved)
    assert torch.equal(torch.get_rng_state(), rng)


def test_cuda_helper_rejects_cpu_before_allocating() -> None:
    with pytest.raises(ValueError, match="requires CUDA"):
        CollectorInputs(4, 3, 2, torch.device("cpu"))


@pytest.mark.integration
@pytest.mark.parametrize("history_length", [1, 3])
@pytest.mark.parametrize("amp_dtype", [None, torch.bfloat16])
def test_cuda_endpoint_reuse_matches_history_and_policy(history_length: int, amp_dtype: torch.dtype | None) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.device("cuda:0")
    n, frame_dim, goal_dim = 8, 7, 5
    spec = ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (frame_dim,), dtype=np.float32), history_length)
    with torch.inference_mode():
        transfer = CollectorInputs(n, frame_dim, goal_dim, device)
        baseline = CollectorHistory(n, spec, device)
        merged = CollectorHistory(n, spec, device)
        policy = Policy(frame_dim, goal_dim, 4, history_length, hidden=(32, 16), amp_dtype=amp_dtype).to(device)
        pointers = None
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
        for step in range(24):
            frame = torch.arange(n * frame_dim, dtype=torch.float32).reshape(n, frame_dim) / 100 + step
            goal = torch.arange(n * goal_dim, dtype=torch.float32).reshape(n, goal_dim) / 100 - step
            reset = torch.ones(n, dtype=torch.bool) if step == 0 else (torch.arange(n) + step) % 3 == 0
            expected_frame, expected_goal, expected_reset = frame.to(device), goal.to(device), reset.to(device)
            actual = transfer.transfer(frame, goal, reset)
            current = (actual.frame.data_ptr(), actual.goal.data_ptr(), actual.episode_reset.data_ptr())
            if pointers is None:
                pointers = current
            assert current == pointers
            assert not actual.frame.is_contiguous() and not actual.goal.is_contiguous()
            if step == 0:
                baseline.initialize(expected_frame)
                merged.initialize(actual.frame)
            else:
                baseline.append(expected_frame, expected_reset)
                merged.append(actual.frame, actual.episode_reset)
            assert torch.equal(actual.frame, expected_frame)
            assert torch.equal(actual.goal, expected_goal)
            assert torch.equal(actual.episode_reset, expected_reset)
            assert torch.equal(merged.window, baseline.window)
            if step % 8 == 0:
                policy.dec[-1].bias.add_(0.001)
                policy.obs_norm.update_tensor(expected_frame)
                policy.goal_norm.update_tensor(expected_goal)
            torch.testing.assert_close(
                policy(merged.window, actual.goal), policy(baseline.window, expected_goal), rtol=0, atol=0
            )
        # No host value assertions or action.to(CPU) between these transfers:
        # a repeated pinned staging overwrite must be guarded by the H2D event.
        retained = []
        for step in range(128):
            actual = transfer.transfer(
                torch.full((n, frame_dim), float(step)),
                torch.full((n, goal_dim), float(-step)),
                torch.full((n,), bool(step % 2), dtype=torch.bool),
            )
            retained.append((actual.frame.clone(), actual.goal.clone(), actual.episode_reset.clone()))
        transfer.finish()
        for step, (frame, goal, reset) in enumerate(retained):
            assert torch.equal(frame.cpu(), torch.full((n, frame_dim), float(step)))
            assert torch.equal(goal.cpu(), torch.full((n, goal_dim), float(-step)))
            assert torch.equal(reset.cpu(), torch.full((n,), bool(step % 2), dtype=torch.bool))
        assert torch.equal(cpu_rng, torch.get_rng_state())
        assert torch.equal(gpu_rng, torch.cuda.get_rng_state(device))
