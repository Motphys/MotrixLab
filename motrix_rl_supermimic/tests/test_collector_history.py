# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Online windows preserve actual noisy measurements and episode boundaries."""

from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
import torch
from motrix_rl_supermimic.collector import same_observation_group
from motrix_rl_supermimic.collector_history import CollectorHistory

from motrix_env_core.array.env import EnvObs
from motrix_env_core.manager.observations import (
    ObservationGroupEntry,
    ObservationManager,
    ObservationTermEntry,
)
from motrix_env_core.manager.resolver import ObservationTermCall
from motrix_env_core.observations import ObservationGroupSpec


@pytest.mark.parametrize("history_length", [1, 10])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=[pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")],
        ),
    ],
)
def test_online_history_matches_manager_and_independent_frame_sequence(history_length: int, device: str) -> None:
    n, d = 4, 5
    call = ObservationTermCall(lambda ctx: torch.zeros(n, d), (), group="policy", name="frame")
    manager = ObservationManager(
        {
            "policy": ObservationGroupEntry(
                "policy", (ObservationTermEntry("frame", call, d, history_length, False),), d
            )
        },
        n,
    )
    frame = torch.zeros(n, d)
    publisher = manager.group_publisher("policy")

    def publish(output: EnvObs, reset_mask: torch.Tensor) -> None:
        publisher((frame,), output.policy, reset_mask)
        reset_mask.fill_(False)

    manager.bind_observe_kernel(lambda out: out.policy.copy_(frame), publish_kernel=publish)
    history = CollectorHistory(n, manager.spec.policy, torch.device(device))
    window_ptr, scratch_ptr = history.window.data_ptr(), history._scratch.data_ptr()
    sequence: list[list[torch.Tensor]] = [[] for _ in range(n)]
    generator = torch.Generator().manual_seed(314)
    for step in range(31):
        frame.copy_(torch.randn(n, d, generator=generator))
        # Both termination and truncation reset lanes; sim-only reset at step 5
        # deliberately does not set this episode-boundary mask.
        reset = torch.full((n,), step == 0)
        if step in (3, 11, 20):
            reset[[0, 2]] = True
        manager.reset(reset.nonzero().flatten())
        manager.begin_step()
        manager.commit()
        if step == 0:
            history.initialize(frame.to(device))
        else:
            history.append(frame.to(device), reset.to(device))
        for lane in range(n):
            if reset[lane]:
                sequence[lane] = [frame[lane].clone() for _ in range(history_length)]
            else:
                sequence[lane] = (sequence[lane] + [frame[lane].clone()])[-history_length:]
        expected = torch.stack([torch.stack(row) for row in sequence])
        assert torch.equal(history.window.cpu(), expected)
        assert torch.equal(history.window.cpu(), manager.observation.policy)
        assert history.window.is_contiguous()
        assert history.window.data_ptr() == window_ptr
        assert history._scratch.data_ptr() == scratch_ptr
        if step in (5, 17):
            before = history.window.clone()
            manager.preview(torch.tensor([1, 3]))
            assert torch.equal(history.window, before)
    # A reused/overwritten env frame must not mutate retained measurements.
    before = history.window.clone()
    frame.fill_(999)
    assert torch.equal(history.window, before)


def test_policy_contract_comparison_rejects_dtype_bounds_and_history_changes() -> None:
    spec = ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (5,), dtype=np.float32), 10, False)
    assert same_observation_group(spec, replace(spec))
    assert not same_observation_group(spec, replace(spec, history_length=1))
    assert not same_observation_group(spec, replace(spec, flatten_history_dim=True))
    assert not same_observation_group(
        spec, replace(spec, frame_space=gym.spaces.Box(-np.inf, np.inf, (5,), dtype=np.float64))
    )
    assert not same_observation_group(spec, replace(spec, frame_space=gym.spaces.Box(-1, 1, (5,), dtype=np.float32)))
