# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compiled normalizer math preserves sequential updates and borrowed state."""

import copy
from collections.abc import Mapping

import pytest
import torch
from motrix_rl_supermimic.actor_graph import NormalizerSnapshots
from motrix_rl_supermimic.networks import NormStatsView, RunningNorm, WorldModel
from motrix_rl_supermimic.world_state import EuclideanState, StateStatistics, WorldStateManager


class DriftState(EuclideanState):
    def capture(self, sim: Mapping[str, torch.Tensor], out: torch.Tensor) -> None:
        out.copy_(sim["state"])

    def targets(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        delta = self.delta(state, next_state)
        return delta - state * dt if structured else delta

    def statistics(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> StateStatistics:
        return StateStatistics(
            self.features(state),
            self.targets(state, next_state, structured=structured, dt=dt),
            self.delta(state, next_state),
        )


def make_model(structured: bool = False) -> WorldModel:
    world = WorldStateManager({"drift": DriftState(3), "other": DriftState(2)})
    return WorldModel(world, context_dim=2, hidden=(8,), structured=structured, action_dim=2)


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("initial_count", [0.0, 3.0, 4.0, 8.0])
def test_compiled_norms_match_sequential_eager_and_preserve_views(structured: bool, initial_count: float) -> None:
    # Isolate distinct static cap/shape specializations without increasing compile limits.
    torch.compiler.reset()
    baseline = make_model(structured)
    baseline_norms = (baseline.in_norm, baseline.out_norm, baseline.inc_norm)
    for i, norm in enumerate(baseline_norms):
        norm.mean.copy_(torch.linspace(-0.4, 0.6, norm.mean.numel()))
        norm.var.copy_(torch.linspace(0.2, 1.2, norm.var.numel()))
        norm.count.fill_(initial_count)
        norm.max_count = 4.0 + i
    candidate = copy.deepcopy(baseline)
    norms = (candidate.in_norm, candidate.out_norm, candidate.inc_norm)
    borrowed = tuple(tuple(buffer.view_as(buffer) for buffer in norm.buffers()) for norm in norms)
    pointers = tuple(tuple(buffer.data_ptr() for buffer in norm.buffers()) for norm in norms)
    adapters = tuple(NormStatsView(norm) for norm in norms)
    snapshots = NormalizerSnapshots()
    snapshot_model = snapshots.model_view(candidate, norms)
    snapshot_norms = (snapshot_model.in_norm, snapshot_model.out_norm, snapshot_model.inc_norm)
    snapshot_pointers = tuple(tuple(buffer.data_ptr() for buffer in norm.buffers()) for norm in snapshot_norms)
    # CPU validates the very helper installed by the CUDA-only public entrypoint.
    update = torch.compile(candidate._update_norms_tensor, backend="aot_eager", fullgraph=True, dynamic=False)
    generator = torch.Generator().manual_seed(171)
    for n in (0, 2, 3, 0, 1):
        state = torch.randn(2, n, 5, generator=generator)
        following = state + torch.randn(2, n, 5, generator=generator) * 0.1
        action = torch.randn(2, n, 2, generator=generator)
        context = torch.randn(2, n, 2, generator=generator) + 0.7
        inputs = tuple(value.clone() for value in (state, following, action, context))
        snapshot_before = tuple(tuple(buffer.clone() for buffer in norm.buffers()) for norm in snapshot_norms)
        rng = torch.get_rng_state().clone()
        baseline.update_norms(state, following, action, context)
        update(state, following, action, context)
        assert torch.equal(torch.get_rng_state(), rng)
        for value, original in zip((state, following, action, context), inputs, strict=True):
            torch.testing.assert_close(value, original, rtol=0, atol=0)
        # Snapshots are read-only during ingestion and refresh only at the explicit boundary.
        for snapshot, previous in zip(snapshot_norms, snapshot_before, strict=True):
            for buffer, original in zip(snapshot.buffers(), previous, strict=True):
                torch.testing.assert_close(buffer, original, rtol=0, atol=0)
        snapshots.sync()
        for expected, actual, snapshot, views, adapter in zip(
            baseline_norms, norms, snapshot_norms, borrowed, adapters, strict=True
        ):
            for name, buffer in expected.named_buffers():
                torch.testing.assert_close(actual.get_buffer(name), buffer, rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(snapshot.get_buffer(name), buffer, rtol=2e-5, atol=2e-6)
            for view, buffer in zip(views, actual.buffers(), strict=True):
                torch.testing.assert_close(view, buffer)
            torch.testing.assert_close(adapter._mean.flatten(), actual.mean)
            torch.testing.assert_close(adapter._var.flatten(), actual.var)
            probe = torch.linspace(-1, 1, expected.mean.numel())[None]
            torch.testing.assert_close(actual(probe), expected(probe), rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(actual.std(), expected.std(), rtol=2e-5, atol=2e-6)
        assert tuple(tuple(buffer.data_ptr() for buffer in norm.buffers()) for norm in norms) == pointers
        assert (
            tuple(tuple(buffer.data_ptr() for buffer in norm.buffers()) for norm in snapshot_norms) == snapshot_pointers
        )
    torch.compiler.reset()


def test_tensor_norm_accepts_whole_crossing_batch_then_freezes() -> None:
    norm = RunningNorm(1, max_count=3)
    norm.update_tensor(torch.tensor([[1.0], [3.0]]))
    norm.update_tensor(torch.tensor([[5.0], [7.0]]))
    torch.testing.assert_close(norm.count, torch.tensor(4.0))
    torch.testing.assert_close(norm.mean, torch.tensor([4.0]))
    torch.testing.assert_close(norm.var, torch.tensor([5.0]))
    before = {name: buffer.clone() for name, buffer in norm.named_buffers()}
    norm.update_tensor(torch.tensor([[float("nan")]]))
    for name, buffer in norm.named_buffers():
        torch.testing.assert_close(buffer, before[name], rtol=0, atol=0)


def test_compile_norm_updates_rejects_cpu() -> None:
    model = make_model()
    with pytest.raises(ValueError, match="require CUDA"):
        model.compile_norm_updates()
    # A rejected opt-in leaves the normal eager entrypoint usable.
    state = torch.ones(2, 5)
    model.update_norms(state, state + 0.1, torch.ones(2, 2), torch.zeros(2, 2))
    torch.testing.assert_close(model.in_norm.count, torch.tensor(2.0))
