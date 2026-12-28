# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph world-model full-window loss.

The graphed callable owns the tensor-only loss forward and its autograd
backward replay. Sampling, running-normalizer updates, gradient clipping and
the optimizer step remain in the learner loop. The network's prediction de-normalization uses the ``out_norm``
statistics while the loss scale uses the ``inc_norm`` statistics. Both are
updated in place so eager and captured rollouts see the same buffers.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from motrix_rl_supermimic.loss_graph import TensorTuple, capture_loss_graph
from motrix_rl_supermimic.networks import WorldModel
from motrix_rl_supermimic.world_state import select_active, stack_states

__all__ = ["FlattenFullLoss", "WMLossGraph"]


class FlattenFullLoss(nn.Module):
    """Full-window WM loss shared by eager and captured training."""

    def __init__(
        self,
        wm: WorldModel,
        err_floor: torch.Tensor,
        window: int,
        batch: int,
        normalize_context: Callable[[torch.Tensor], torch.Tensor],
        *,
        normalize_latent_loss: bool = False,
    ) -> None:
        super().__init__()
        self.wm = wm
        self.window, self.batch = window, batch
        self.normalize_context = normalize_context
        self.register_buffer("err_floor", err_floor.detach().clone())
        self.normalize_latent_loss = normalize_latent_loss

    @torch.no_grad()
    def sync_norms(self, err_floor: torch.Tensor) -> None:
        # Running norms are live model buffers. Only the external floor needs a copy.
        self.err_floor.copy_(err_floor)

    def forward(
        self,
        initial_flat: torch.Tensor,
        actions: torch.Tensor,
        xis: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        initial_code: torch.Tensor | None = None,
        latent_targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        world = self.wm.world_state
        initial = state = world.unpack(initial_flat)
        code = initial_code
        predictions, codes, outputs = [], [], []
        for j in range(self.window):
            active = mask[:, j].bool()
            state = select_active(active, state, initial)
            if code is not None:
                code = torch.where(active[:, None], code, initial_code)
            context = self.normalize_context(xis[:, j])
            state, code, raw = self.wm.transition(state, actions[:, j], context, code)
            predictions.append(state)
            outputs.append(raw)
            if code is not None:
                codes.append(code)
        states = stack_states(predictions, dim=1)
        scale = torch.maximum(self.wm.inc_norm.std(), self.err_floor)
        error = world.loss(states, world.unpack(targets), torch.stack(outputs, 1), scale)
        if latent_targets is not None:
            latent_error = (torch.stack(codes, 1) - latent_targets).square().mean(-1)
            if self.normalize_latent_loss:
                weights = mask[..., None]
                count = weights.sum().clamp_min(1)
                mean = (latent_targets * weights).sum((0, 1)) / count
                variance = ((latent_targets - mean).square() * weights).sum((0, 1)) / count
                latent_error = latent_error / variance.mean().clamp_min(1e-6)
            error = error + latent_error
        return (error * mask).sum() / self.batch


class WMLossGraph:
    """Lazily captured WM loss callable; intentionally not an ``nn.Module``.

    Capture must not consume training randomness beyond the warmup runs on the
    provided sample arguments; the input signature is fixed after capture and
    shape changes are an error, never a silent eager fallback.
    """

    def __init__(
        self,
        wm: WorldModel,
        err_floor: torch.Tensor,
        normalize_context: Callable[[torch.Tensor], torch.Tensor],
        window: int,
        batch: int,
        compile_kernel: bool = False,
        *,
        normalize_latent_loss: bool = False,
    ) -> None:
        self.wm = wm
        self.err_floor = err_floor
        self.normalize_context = normalize_context
        self.window, self.batch = window, batch
        self.compile_kernel = compile_kernel
        self.normalize_latent_loss = normalize_latent_loss
        self.module: FlattenFullLoss | None = None
        self.callable: Callable[..., TensorTuple] | None = None
        self.key: tuple[tuple[tuple[int, ...], torch.dtype, torch.device, bool], ...] | None = None

    def __call__(
        self,
        initial_flat: torch.Tensor,
        actions: torch.Tensor,
        xis: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
        *codes: torch.Tensor,
    ) -> torch.Tensor:
        args = (initial_flat, actions, xis, targets, mask, *codes)
        key = tuple((tuple(x.shape), x.dtype, x.device, x.requires_grad) for x in args)
        if self.callable is None:
            self.module = FlattenFullLoss(
                self.wm,
                self.err_floor,
                self.window,
                self.batch,
                self.normalize_context,
                normalize_latent_loss=self.normalize_latent_loss,
            )
            if self.compile_kernel:
                self.module.forward = torch.compile(self.module.forward, dynamic=False)
            with torch.random.fork_rng(devices=[initial_flat.device]):
                graph = capture_loss_graph(self.module, args, warmup_iters=3)
            self.callable, self.key = graph, key
        if key != self.key:
            raise RuntimeError("WM loss input signature changed; recapture disabled")
        self.module.sync_norms(self.err_floor)
        (loss,) = self.callable(*args)
        return loss
