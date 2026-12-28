# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Capture a differentiable loss and its auxiliary tensors on a private CUDA stream."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.autograd.function import once_differentiable

TensorTuple = tuple[torch.Tensor, ...]


def capture_loss_graph(
    module: nn.Module,
    sample_args: TensorTuple,
    *,
    warmup_iters: int,
    parameter_grad_callback: Callable[[tuple[torch.Tensor | None, ...]], None] | None = None,
) -> Callable[..., TensorTuple]:
    """Capture a scalar loss (first output) and optional detached auxiliary outputs.

    Each loss owns a capture stream and memory pool. cuBLAS keys workspace by
    capture stream, so the WM and actor must capture separately to replay on
    different streams without sharing scratch memory.

    A parameter-gradient callback owns parameter ``.grad`` writes and processing;
    those gradients are not returned to AccumulateGrad. Such a loss must be
    consumed once by its update owner, not treated as a composable autograd loss
    when the callback performs nonlinear processing such as clipping.
    """
    device = sample_args[0].device
    parameters = tuple(p for p in module.parameters() if p.requires_grad)
    static_args = tuple(arg.detach().clone().requires_grad_(arg.requires_grad) for arg in sample_args)
    grad_arg_indices = [i for i, arg in enumerate(static_args) if arg.requires_grad]
    grad_inputs = tuple(static_args[i] for i in grad_arg_indices) + parameters

    with torch.cuda.device(device):
        capture_stream = torch.cuda.Stream(device=device)
        pool = torch.cuda.graph_pool_handle()
        forward_graph = torch.cuda.CUDAGraph()
        backward_graph = torch.cuda.CUDAGraph()

        torch.cuda.synchronize(device)
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            for _ in range(warmup_iters):
                output = module(*static_args)
                loss = output if isinstance(output, torch.Tensor) else output[0]
                torch.autograd.grad(loss, grad_inputs, allow_unused=True)
            del output, loss

        with torch.cuda.graph(forward_graph, pool=pool, stream=capture_stream):
            output = module(*static_args)
            static_outputs = (output,) if isinstance(output, torch.Tensor) else output

        grad_loss = torch.ones_like(static_outputs[0])
        with torch.cuda.graph(backward_graph, pool=pool, stream=capture_stream):
            static_grads = torch.autograd.grad(static_outputs[0], grad_inputs, grad_loss, allow_unused=True)
            if parameter_grad_callback is not None:
                # The callback owns parameter .grad storage and processing. Do
                # not return these gradients to AccumulateGrad a second time.
                parameter_grad_callback(static_grads[len(grad_arg_indices) :])

    class ReplayLoss(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *inputs):
            for static, current in zip(static_args, inputs[: len(static_args)], strict=True):
                static.copy_(current)
            forward_graph.replay()
            loss, *aux = (tensor.detach() for tensor in static_outputs)
            ctx.mark_non_differentiable(*aux)
            return (loss, *aux)

        @staticmethod
        @once_differentiable
        def backward(ctx, grad, *aux_grads):
            grad_loss.copy_(grad)
            backward_graph.replay()
            arg_grads = [None] * len(static_args)
            for i, arg_grad in zip(grad_arg_indices, static_grads[: len(grad_arg_indices)], strict=True):
                arg_grads[i] = arg_grad
            parameter_grads = static_grads[len(grad_arg_indices) :]
            if parameter_grad_callback is not None:
                parameter_grads = (None,) * len(parameters)
            return (*arg_grads, *parameter_grads)

    def replay(*args: torch.Tensor) -> TensorTuple:
        return ReplayLoss.apply(*args, *parameters)

    return replay
