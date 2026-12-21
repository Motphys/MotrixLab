# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Opt-in actor imagination/loss CUDA graph; optimizers and critic training stay in the Learner.

Only the actual policy parameters are registered with the graphed module. WM
and critic views share their live weights, frozen by policy_update's
try/finally, while all running normalizers use address-stable private buffer
snapshots refreshed before every call.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import torch
from torch import nn

from motrix_rl_supermimic.actor import ActorLoss, ActorModels, ActorUpdate, process_actor_gradients
from motrix_rl_supermimic.config import TrainerCfg
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.loss_graph import capture_loss_graph
from motrix_rl_supermimic.networks import PolicyBase, RunningNorm

__all__ = ["ActorLossGraph"]


GraphInputs = tuple[torch.Tensor, ...]
GraphOutputs = tuple[torch.Tensor, ...]
InputSignature = tuple[tuple[tuple[int, ...], torch.dtype, torch.device, bool], ...]
ModuleT = TypeVar("ModuleT", bound=nn.Module)


class NormalizerSnapshots:
    """Private, address-stable buffers with explicitly declared model norms."""

    def __init__(self) -> None:
        self.pairs: list[tuple[RunningNorm, RunningNorm]] = []

    def model_view(self, module: ModuleT, norms: tuple[RunningNorm, ...]) -> ModuleT:
        # Deepcopy a private model shell, sharing child modules and parameters
        # except the explicitly supplied normalizers. No private module-tree writes.
        # A shared ancestor would bypass the memo entry for a nested normalizer.
        isolated = set(norms)
        memo = {id(child): child for child in module.children() if isolated.isdisjoint(child.modules())}
        memo.update((id(parameter), parameter) for parameter in module.parameters())
        memo.update((id(buffer), buffer) for buffer in module.buffers())
        for actual in norms:
            snapshot = copy.deepcopy(actual)
            memo[id(actual)] = snapshot
            self.pairs.append((actual, snapshot))
        return copy.deepcopy(module, memo)

    @torch.no_grad()
    def sync(self) -> None:
        for actual, snapshot in self.pairs:
            for name, value in actual.named_buffers():
                snapshot.get_buffer(name).copy_(value)


class ActorGradients:
    """Fixed actor gradient buffers; optimizer and EMA are deliberately excluded."""

    def __init__(self, parameters: tuple[nn.Parameter, ...], nonfinite: torch.Tensor) -> None:
        self.parameters = parameters
        self.buffers: tuple[torch.Tensor | None, ...] = tuple(None for _ in parameters)
        self.nonfinite = nonfinite
        self.norm = torch.zeros_like(nonfinite)
        # Capture executes the body once. Enable counting only for real replays.
        self.count_enabled = torch.zeros_like(nonfinite)

    @torch.no_grad()
    def __call__(self, gradients: tuple[torch.Tensor | None, ...]) -> None:
        for parameter, gradient in zip(self.parameters, gradients, strict=True):
            if gradient is None:
                parameter.grad = None
            else:
                if parameter.grad is None:
                    parameter.grad = torch.empty_like(gradient)
                parameter.grad.copy_(gradient)
        self.norm.copy_(process_actor_gradients(self.parameters, self.nonfinite, count_enabled=self.count_enabled))


class ActorLossGraph:
    """Per-learner lazy capture cache, deliberately not an nn.Module.

    Capture warmup must not consume training randomness. Input signatures are
    fixed after capture; changing them is an error, never an eager fallback.
    This manager is an ordinary learner attribute, not checkpoint payload.
    Its loss must be consumed once by ``backward(loss)`` as a complete actor
    update, not composed with other losses: gradient clipping is nonlinear.
    """

    def __init__(
        self, pi: PolicyBase, models: ActorModels, task: ImaginedTask, cfg: TrainerCfg, *, nonfinite: torch.Tensor
    ) -> None:
        self.gradients = ActorGradients(tuple(p for p in pi.parameters() if p.requires_grad), nonfinite)
        self.pi = pi
        self.models = models
        self.task = task
        self.cfg = cfg
        self.capture: CapturedActorLoss | None = None

    def __call__(
        self,
        initial_flat: torch.Tensor,
        xi: torch.Tensor,
        frame: torch.Tensor,
        previous: torch.Tensor,
        obs: torch.Tensor,
        goal_sequence: torch.Tensor,
        latent: torch.Tensor | None = None,
    ) -> ActorUpdate:
        args = tuple(x.contiguous() for x in (initial_flat, xi, frame, previous, obs, goal_sequence))
        if latent is not None:
            args += (latent.contiguous(),)
        key = tuple((tuple(x.shape), x.dtype, x.device, x.requires_grad) for x in args)
        if self.capture is None:
            self.capture = self._capture(args, key)
        capture = self.capture
        if key != capture.signature:
            raise RuntimeError("Actor input signature changed; recapture disabled")
        capture.norms.sync()
        return ActorUpdate(*capture.replay(*args))

    def backward(self, loss: torch.Tensor) -> torch.Tensor:
        """Replay backward, clipping and sanitization once; leave native step outside."""
        for parameter, gradient in zip(self.gradients.parameters, self.gradients.buffers, strict=True):
            parameter.grad = gradient
        loss.backward()
        return self.gradients.norm.clone()

    def reset(self) -> None:
        """Discard ephemeral capture state when restoring a checkpoint."""
        self.capture = None
        self.gradients = ActorGradients(self.gradients.parameters, self.gradients.nonfinite)
        self.pi.zero_grad(set_to_none=True)

    def _capture(self, args: GraphInputs, signature: InputSignature) -> CapturedActorLoss:
        norms = NormalizerSnapshots()
        pi = norms.model_view(self.pi, tuple(self.pi.normalizers().values()))
        wm, critic = self.models.wm, self.models.critic
        wm_norms = (wm.in_norm, wm.out_norm, wm.inc_norm)
        if wm.latent.running is not None:
            wm_norms += (wm.latent.running,)
        models = ActorModels(
            wm=norms.model_view(wm, wm_norms),
            critic=norms.model_view(critic, (critic.norm,)),
            history_mode=self.models.history_mode,
        )
        module = ActorLoss(pi, models, self.task, self.cfg)
        norms.sync()
        prior_grads = tuple(p.grad for p in self.gradients.parameters)
        self.pi.zero_grad(set_to_none=True)
        self.gradients.count_enabled.zero_()
        rng_cpu = torch.get_rng_state().clone()
        rng_cuda = torch.cuda.get_rng_state_all()
        # Third-party capability detection: supported Torch versions do not all
        # expose the compiled-autograd capture-stream override.
        override = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        try:
            if override is not None:
                override(True)
            replay = capture_loss_graph(module, args, warmup_iters=1, parameter_grad_callback=self.gradients)
            self.gradients.buffers = tuple(p.grad for p in self.gradients.parameters)
            self.gradients.norm.zero_()
            self.gradients.count_enabled.fill_(1)
            torch.cuda.synchronize()
        finally:
            for parameter, gradient in zip(self.gradients.parameters, prior_grads, strict=True):
                parameter.grad = gradient
            if override is not None:
                override(False)
            torch.set_rng_state(rng_cpu)
            torch.cuda.set_rng_state_all(rng_cuda)
        return CapturedActorLoss(module, norms, replay, signature)


@dataclass
class CapturedActorLoss:
    """Publish the captured module and its fixed signature together."""

    module: ActorLoss
    norms: NormalizerSnapshots
    replay: Callable[..., GraphOutputs]
    signature: InputSignature
