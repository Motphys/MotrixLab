# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from motrix_rl_supermimic.loss_graph import capture_loss_graph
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
