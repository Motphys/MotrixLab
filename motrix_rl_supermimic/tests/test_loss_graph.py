# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from motrix_rl_supermimic.actor_graph import ActorGradients
from motrix_rl_supermimic.loss_graph import capture_loss_graph
from motrix_rl_supermimic.optim import MuonAdam
from torch import nn


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_concurrent_loss_graphs_capture_separately_and_replay_gradients():
    class Loss(nn.Linear):
        def forward(self, x):
            if torch.cuda.is_current_stream_capturing():
                self.capture_stream = torch.cuda.current_stream()
            output = super().forward(x)
            return output.square().mean(), output.detach()

    losses = [Loss(32, 16, device="cuda") for _ in range(2)]
    references = [copy.deepcopy(loss) for loss in losses]
    sample = torch.zeros(64, 32, device="cuda")
    captured = [capture_loss_graph(loss, (sample,), warmup_iters=1) for loss in losses]
    # cuBLAS can reuse workspace across captures on one stream, even with separate graph pools.
    assert losses[0].capture_stream != losses[1].capture_stream

    main = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    inputs = [torch.randn_like(sample) for _ in losses]
    side.wait_stream(main)
    results = []
    for replay, stream, value in zip(captured, (main, side), inputs, strict=True):
        with torch.cuda.stream(stream):
            loss, output = replay(value)
            loss.backward()
            results.append((loss, output))
    main.wait_stream(side)

    for model, reference, value, (loss, output) in zip(losses, references, inputs, results, strict=True):
        expected_loss, expected_output = reference(value)
        expected_loss.backward()
        torch.testing.assert_close(loss, expected_loss)
        torch.testing.assert_close(output, expected_output)
        for parameter, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(parameter.grad, expected.grad)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_processed_backward_replays_nonfinite_and_native_muon_updates() -> None:
    class Loss(nn.Sequential):
        def forward(self, x):
            return super().forward(x).sum()

    model = Loss(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 1)).cuda()
    reference = copy.deepcopy(model)
    optimizers = [MuonAdam(m, [m], lr=1e-3) for m in (model, reference)]
    counter = torch.zeros((), device="cuda")
    processing = ActorGradients(tuple(model.parameters()), counter)
    sample = torch.ones(3, 4, device="cuda")
    replay = capture_loss_graph(model, (sample,), warmup_iters=1, parameter_grad_callback=processing)
    addresses = [p.grad.data_ptr() for p in model.parameters()]
    assert counter == 0
    assert not optimizers[0].muon.state and not optimizers[0].adam.state
    processing.count_enabled.fill_(1)
    expected_count = 0
    for scale, lr in ((1.0, 1e-3), (1000.0, 0.0), (float("inf"), 0.0), (float("nan"), 0.0), (0.01, 3e-4)):
        value = sample * scale
        reference.zero_grad(set_to_none=True)
        loss = reference(value)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        nn.utils.clip_grad_value_(reference.parameters(), 0.1)
        expected_count += int(not torch.isfinite(norm))
        for parameter in reference.parameters():
            parameter.grad.copy_(torch.where(torch.isfinite(parameter.grad), parameter.grad, 0))
        replay(value)[0].backward()
        torch.testing.assert_close(processing.norm, norm, equal_nan=True)
        assert counter == expected_count
        assert [p.grad.data_ptr() for p in model.parameters()] == addresses
        for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad)
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
        for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, expected)
