# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Differentiable imagination and actor objective shared by eager and captured training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn

from motrix_env_core.observations import append_observation
from motrix_rl_supermimic.config import TrainerCfg
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.networks import Critic, PolicyBase, WorldModel
from motrix_rl_supermimic.survival import SurvivalCumprod
from motrix_rl_supermimic.world_state import WorldState, stack_states


@dataclass
class ActorModels:
    """Borrowed models; Learner owns device, freezing, updates and checkpoints."""

    wm: WorldModel
    critic: Critic


class ActorUpdate(NamedTuple):
    """Actor objective output; only loss retains the policy gradient path."""

    loss: torch.Tensor
    critic_features: torch.Tensor
    rewards: torch.Tensor
    terminations: torch.Tensor
    survival_before: torch.Tensor


class RolloutResult(NamedTuple):
    """Differentiable H rewards/terminations and H+1 critic inputs."""

    rewards: torch.Tensor
    terminations: torch.Tensor
    critic_features: torch.Tensor


@torch.no_grad()
def process_actor_gradients(
    parameters: tuple[nn.Parameter, ...], nonfinite: torch.Tensor, *, count_enabled: torch.Tensor | int = 1
) -> torch.Tensor:
    """Return the pre-clip norm and sanitize gradients in place, preserving replay addresses."""
    norm = nn.utils.clip_grad_norm_(parameters, 1.0)
    nn.utils.clip_grad_value_(parameters, 0.1)
    nonfinite.add_((~torch.isfinite(norm)).to(nonfinite.dtype) * count_enabled)
    for parameter in parameters:
        grad = parameter.grad
        if grad is not None:
            grad.masked_fill_(~torch.isfinite(grad), 0.0)
    return norm


class ActorRollout:
    """Run the full policy horizon, then evaluate the trajectory as one batch."""

    def __init__(self, pi: PolicyBase, wm: WorldModel, task: ImaginedTask, cfg: TrainerCfg) -> None:
        self.pi = pi
        self.wm = wm
        self.contexts = task.contexts
        self.heads = task.heads
        self.horizon = cfg.horizon
        self.state_dependent_goal = task.imagination.state_dependent_goal
        if cfg.compile_actor_kernel:
            self.step = torch.compile(self.step, dynamic=False)
            # Bound fusion across shared trajectory and endpoint backward reductions.
            self.evaluate = torch.compile(self.evaluate, dynamic=False, options={"max_fusion_size": 16})

    def step(
        self,
        state: WorldState,
        obs: torch.Tensor,
        xi: torch.Tensor,
        context: torch.Tensor,
        frame: torch.Tensor,
        goal: torch.Tensor,
        previous: torch.Tensor,
        z: torch.Tensor | None,
        latent: torch.Tensor | None,
    ) -> tuple[
        WorldState,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        action, aux_loss = self.pi.forward_with_aux(obs, goal, z, None if latent is None else latent.detach())
        frame = frame + 1
        state, latent, _ = self.wm.transition(state, action, context, latent)
        ctx = self.contexts.policy_context(state, frame, xi, action, previous)
        obs = append_observation(obs, self.heads.observation(ctx))
        next_goal = self.heads.goal(ctx) if self.state_dependent_goal else None
        return state, action, obs, frame, latent, next_goal, aux_loss

    def evaluate(
        self,
        states: WorldState,
        frames: torch.Tensor,
        actions: torch.Tensor,
        previous: torch.Tensor,
        xi: torch.Tensor,
        context: torch.Tensor,
        goals: torch.Tensor,
    ) -> RolloutResult:
        """Evaluate H endpoints and H+1 critic rows with shared task derivations."""
        steps, batch = goals.shape[:2]
        reward, critic = self.contexts.trajectory(
            frames,
            states,
            actions,
            previous,
            xi.expand(steps - 1, -1, -1).flatten(0, 1),
            context.expand(steps, -1, -1).flatten(0, 1),
        )
        r = self.heads.reward(reward).view(steps - 1, batch)
        d = self.heads.soft_termination(reward).view(steps - 1, batch)
        observation = self.heads.critic_observation(critic).reshape(steps, batch, -1)
        return RolloutResult(r, d, torch.cat((observation, goals), -1))

    def __call__(
        self,
        initial_flat: torch.Tensor,
        xi: torch.Tensor,
        frame: torch.Tensor,
        previous: torch.Tensor,
        obs: torch.Tensor,
        goal_sequence: torch.Tensor,
        latent: torch.Tensor | None = None,
    ) -> tuple[RolloutResult, torch.Tensor]:
        state = self.contexts.world_state.unpack(initial_flat)
        context = self.heads.normalize_context(xi)
        encoded_goals = None if self.state_dependent_goal else self.pi.encode_goal(goal_sequence)
        goal = goal_sequence[0]
        aux_total = obs.new_zeros(())
        states, frames, goals, actions, previous_actions = [state], [frame], [goal], [], []
        for t in range(self.horizon):
            previous_actions.append(previous)
            z = None if encoded_goals is None else encoded_goals[t]
            state, action, obs, frame, latent, next_goal, aux_loss = self.step(
                state, obs, xi, context, frame, goal, previous, z, latent
            )
            aux_total = aux_total + aux_loss
            if next_goal is not None:
                goal = next_goal
                goals.append(goal)
            else:
                goal = goal_sequence[t + 1]
            states.append(state)
            frames.append(frame)
            actions.append(action)
            previous = action

        def flat(xs: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.stack(xs).flatten(0, 1)

        all_states = stack_states(states, dim=0)
        all_goals = torch.stack(goals) if self.state_dependent_goal else goal_sequence
        return (
            self.evaluate(all_states, flat(frames), flat(actions), flat(previous_actions), xi, context, all_goals),
            aux_total,
        )


class ActorLoss(nn.Module):
    """Apply discounted survival and terminal bootstrap; register only the policy."""

    def __init__(self, pi: PolicyBase, models: ActorModels, task: ImaginedTask, cfg: TrainerCfg) -> None:
        super().__init__()
        self.pi = pi
        self.models = models
        self.cfg = cfg
        self.rollout = ActorRollout(pi, models.wm, task, cfg)

    def forward(
        self,
        initial_flat: torch.Tensor,
        xi: torch.Tensor,
        frame: torch.Tensor,
        previous: torch.Tensor,
        obs: torch.Tensor,
        goal_sequence: torch.Tensor,
        latent: torch.Tensor | None = None,
    ) -> ActorUpdate:
        cfg = self.cfg
        (r, d, features), aux_loss = self.rollout(initial_flat, xi, frame, previous, obs, goal_sequence, latent)
        # Graph-safe survival product: ATen's cumprod backward is not
        # CUDA-graph capturable; this formulation is bit-equal on values and
        # VJP (see tests/test_recipe_contracts.py).
        survival = SurvivalCumprod.apply(1 - d)
        before = torch.cat((torch.ones_like(survival[:1]), survival[:-1]), 0)
        discounts = (cfg.gamma ** torch.arange(cfg.horizon, device=r.device))[:, None]
        objective = (discounts * before * r).sum(0)
        objective = objective + cfg.gamma**cfg.horizon * survival[-1] * self.models.critic(features[-1])
        loss = -objective.mean() + aux_loss
        return ActorUpdate(
            loss,
            features.detach(),
            r.detach(),
            d.detach(),
            before.detach(),
        )
