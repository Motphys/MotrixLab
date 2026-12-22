# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Online windows preserve actual noisy measurements and episode boundaries."""

from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
import torch
from motrix_rl_supermimic.collector import same_observation_group
from motrix_rl_supermimic.collector_history import CollectorHistory, PerceptionHistoryCache
from motrix_rl_supermimic.perception import PerceptionEncoder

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
    history = CollectorHistory.from_frame(frame.to(device), history_length)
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


def test_perception_history_cache_matches_full_reencoding_across_resets_and_snapshots() -> None:
    class _CountingEncoder(PerceptionEncoder):
        def __init__(self, latent_dim: int) -> None:
            super().__init__(latent_dim, history_mode="all")
            self.weight = torch.nn.Parameter(torch.tensor([[1.0, 2.0, -0.5], [-1.0, 0.5, 3.0]]))
            self.frames_encoded = 0

        def forward(self, raw: dict[str, torch.Tensor]) -> torch.Tensor:
            x = raw["sensor"]
            self.frames_encoded += x.shape[:-1].numel()
            return x @ self.weight.T

    class _TemporalEncoder(_CountingEncoder):
        def __init__(self, latent_dim: int) -> None:
            super().__init__(latent_dim)
            self.history_calls = 0

        def encode_history(self, raw: dict[str, torch.Tensor]) -> torch.Tensor:
            self.history_calls += 1
            return super().encode_history(raw)

    n, hist = 3, 4
    gen = torch.Generator().manual_seed(7)
    encoder = _CountingEncoder(2).eval()
    frame0 = torch.randn(n, 3, generator=gen)
    raw_ref = CollectorHistory.from_frame(frame0, hist)
    cache = PerceptionHistoryCache(encoder, {"sensor": frame0}, hist)
    assert encoder.frames_encoded == n
    torch.testing.assert_close(cache.window({"sensor": frame0}), encoder({"sensor": raw_ref.window}))

    for step in range(1, 7):
        frame = torch.randn(n, 3, generator=gen)
        reset = torch.tensor([step == 2, step == 4, False])
        encoder.frames_encoded = 0
        raw_ref.append(frame, reset)
        cache.append({"sensor": frame}, reset)
        # Only one new frame per env is encoded per step (not hist frames).
        assert encoder.frames_encoded == n
        expected = encoder({"sensor": raw_ref.window})
        torch.testing.assert_close(cache.window({"sensor": frame}), expected)

    # Snapshot update must rebuild the entire latent window with the new weights.
    with torch.no_grad():
        encoder.weight.mul_(2.0).add_(0.25)
    encoder.frames_encoded = 0
    cache.invalidate()
    assert encoder.frames_encoded == n * hist
    torch.testing.assert_close(cache.window({"sensor": frame}), encoder({"sensor": raw_ref.window}))

    # Encoders overriding encode_history bypass incremental caching.
    temporal = _TemporalEncoder(2).eval()
    tcache = PerceptionHistoryCache(temporal, {"sensor": frame0}, hist)
    assert temporal.frames_encoded == 0
    out = tcache.window({"sensor": frame0})
    assert temporal.history_calls == 1
    assert out.shape == (n, hist, 2)
