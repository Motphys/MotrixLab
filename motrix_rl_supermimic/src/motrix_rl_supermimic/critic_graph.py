# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Fixed-shape full critic fit capture; normalization stays outside."""

from __future__ import annotations

import copy

import torch
from torch import nn

from motrix_rl_supermimic.networks import Critic, run_mlp


class CriticFitGraph:
    """Borrow live model/Adam storage; the learner owns the graph's lifetime.

    Loading optimizer state invalidates these storage references. The caller must
    discard all graphs after load. Inputs are already normalized and detached.
    """

    def __init__(
        self,
        critic: Critic,
        optimizer: torch.optim.Adam,
        x: torch.Tensor,
        y: torch.Tensor,
        epochs: int,
        minibatches: int,
    ) -> None:
        self.critic, self.optimizer = critic, optimizer
        self.x, self.y = x.detach().clone(), y.detach().clone()
        self.epochs, self.minibatches = epochs, minibatches
        parameters = list(critic.parameters())
        saved_grads = [(p.grad, None if p.grad is None else p.grad.clone()) for p in parameters]
        model = parameters + list(critic.buffers())
        saved_model = [p.detach().clone() for p in model]
        saved_state = copy.deepcopy(optimizer.state_dict())
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(x.device)
        for p in parameters:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            else:
                p.grad.zero_()
        self.grads = [p.grad for p in parameters]
        # Allocate standard Adam state before capture, then roll back this step.
        optimizer.step()
        keys = saved_state["param_groups"][0]["params"]

        def restore() -> None:
            with torch.no_grad():
                for live, saved in zip(model, saved_model, strict=True):
                    live.copy_(saved)
                for p, key in zip(parameters, keys, strict=True):
                    previous = saved_state["state"].get(key, {})
                    for name, value in optimizer.state[p].items():
                        if name in previous:
                            value.copy_(previous[name])
                        else:
                            value.zero_()
                    p.grad.zero_()
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng, x.device)

        restore()
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._step()
            stream.synchronize()
            restore()
            stream.wait_stream(torch.cuda.current_stream(x.device))
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._step()
            stream.synchronize()
        finally:
            restore()
            for p, (original, saved) in zip(parameters, saved_grads, strict=True):
                p.grad = original
                if original is not None:
                    original.copy_(saved)

    def _step(self) -> None:
        self.loss = self.x.new_zeros(())
        for _ in range(self.epochs):
            for ids in torch.randperm(len(self.y), device=self.x.device).tensor_split(self.minibatches):
                if not len(ids):
                    continue
                prediction = run_mlp(self.critic.net, self.x[ids], self.critic.amp_dtype).squeeze(-1)
                loss = (prediction - self.y[ids]).square().mean()
                self.optimizer.zero_grad(set_to_none=False)
                loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.optimizer.step()
                self.loss = loss.detach()

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.x.copy_(x)
        self.y.copy_(y)
        for p, grad in zip(self.critic.parameters(), self.grads, strict=True):
            p.grad = grad
        self.graph.replay()
        return self.loss.clone()
