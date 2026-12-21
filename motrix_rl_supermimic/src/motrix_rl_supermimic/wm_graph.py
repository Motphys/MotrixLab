# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Masked, differentiable world-model rollout shared by eager, compiled and captured training."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from motrix_rl_supermimic.loss_graph import TensorTuple, capture_loss_graph
from motrix_rl_supermimic.networks import WorldModel
from motrix_rl_supermimic.world_state import WorldState, select_active, stack_states


class WMLoss(nn.Module):
    def __init__(
        self,
        wm: WorldModel,
        err_floor: torch.Tensor,
        normalize_context: Callable[[torch.Tensor], torch.Tensor],
        dynamics_context: Callable[[WorldState, torch.Tensor], torch.Tensor] | None = None,
        normalize_latent_loss: bool = False,
    ) -> None:
        super().__init__()
        self.wm = wm
        self.register_buffer("err_floor", err_floor)
        self.normalize_context = normalize_context
        self.dynamics_context = dynamics_context
        self.normalize_latent_loss = normalize_latent_loss

    def forward(
        self,
        initial_flat: torch.Tensor,
        actions: torch.Tensor,
        contexts: torch.Tensor,
        truth: torch.Tensor,
        mask: torch.Tensor,
        initial_code: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        world = self.wm.world_state
        initial = current = world.unpack(initial_flat)
        code = initial_code
        states, codes, outputs = [], [], []
        for j in range(actions.shape[1]):
            active = mask[:, j].bool()
            current = select_active(active, current, initial)
            if code is not None:
                code = torch.where(active[:, None], code, initial_code)
            context = self.normalize_context(contexts[:, j])
            if self.dynamics_context is not None:
                context = self.dynamics_context(current, context)
            current, code, raw = self.wm.transition(current, actions[:, j], context, code)
            states.append(current)
            outputs.append(raw)
            if code is not None:
                codes.append(code)
        predicted = stack_states(states, dim=1)
        scale = torch.maximum(self.wm.inc_norm.std(), self.err_floor)
        error = world.loss(predicted, world.unpack(truth), torch.stack(outputs, 1), scale)
        if targets is not None:
            latent_error = (torch.stack(codes, 1) - targets).square().mean(-1)
            if self.normalize_latent_loss:
                weights = mask[..., None]
                count = weights.sum().clamp_min(1)
                mean = (targets * weights).sum((0, 1)) / count
                variance = ((targets - mean).square() * weights).sum((0, 1)) / count
                latent_error = latent_error / variance.mean().clamp_min(1e-6)
            error = error + latent_error
        return (error * mask).sum() / len(initial_flat)


class WMLossGraph:
    """Capture once. Normalizer updates and restores mutate the same live buffers in place."""

    def __init__(self, module: WMLoss) -> None:
        self.module = module
        self.replay: Callable[..., TensorTuple] | None = None
        self.signature = None

    def __call__(self, *args: torch.Tensor) -> torch.Tensor:
        signature = tuple((x.shape, x.dtype, x.device, x.requires_grad) for x in args)
        if self.replay is None:
            with torch.random.fork_rng(devices=[args[0].device]):
                self.replay = capture_loss_graph(self.module, args, warmup_iters=3)
            self.signature = signature
        if signature != self.signature:
            raise RuntimeError("WM loss input signature changed after capture")
        (loss,) = self.replay(*args)
        return loss
