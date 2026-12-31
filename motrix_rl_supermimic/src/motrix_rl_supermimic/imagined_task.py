# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""The simulator-free task: explicit binding and evaluation layers.

:class:`ImaginedTask` composes two sibling layers over the shared
:class:`~motrix_env_core.manager.context.ManagerContext` contract:

* :class:`TaskHeads` — the pure evaluation layer: context in, task quantities
  out. It never builds contexts and owns no binding machinery.
* :class:`~motrix_rl_supermimic.imagination.ImaginationContextFactory` — the pure
  binding layer: raw flat tensors in, a runnable context out. It never
  consumes the heads.

The facade owns both plus the world-model wiring artifacts, so no object
both produces and consumes the context.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from gymnasium.spaces import Box

from motrix_env_core.manager.actions import build_action, collect_action_simbindings
from motrix_env_core.manager.commands import CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import (
    ObservationRuntime,
    assemble_observation_terms,
    create_observation_groups,
)
from motrix_env_core.manager.resolver import ObservationTermCall, TermCall, resolve_observation_calls
from motrix_env_core.observations import ObservationSpec
from motrix_env_core.rl.manager.resolver import RLManagerTermResolver, TerminationTermCall
from motrix_env_core.rl.manager.rewards import RewardRuntime, create_reward_terms
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_rl_supermimic.imagination import (
    ImaginationContextFactory,
    ImaginationTerm,
    ImaginedExecution,
    bind_dynamics_probe,
)
from motrix_rl_supermimic.world_context import WorldContext
from motrix_rl_supermimic.world_state import WorldStateManager

if TYPE_CHECKING:
    from motrix_rl_supermimic.env import SuperMimicEnvCfg


@dataclass(frozen=True)
class ObservationHeadCall:
    """Compose resolved observations without exposing execution inputs to dispatch."""

    calls: tuple[tuple[ObservationTermCall, int], ...]
    size: int

    def invoke(self, ctx: ManagerContext, *, sim_states: Mapping[str, torch.Tensor]) -> torch.Tensor:
        out = torch.empty((ctx.env_id.numel(), self.size), device=ctx.env_id.device, dtype=torch.float32)
        offset = 0
        for call, size in self.calls:
            call.observe(ctx, out[:, offset : offset + size], sim_states=sim_states)
            offset += size
        return out


@dataclass(frozen=True)
class RewardHeadCall:
    calls: tuple[tuple[TermCall, float], ...]

    def invoke(self, ctx: ManagerContext, *, sim_states: Mapping[str, torch.Tensor]) -> torch.Tensor:
        total = ctx.env_id.new_zeros(ctx.env_id.shape, dtype=torch.float32)
        for call, weight in self.calls:
            total = total + call.invoke(ctx, sim_states=sim_states).to(torch.float32) * weight
        return total


class TaskHeads:
    """Pure evaluation of the assembled Manager numerical calls.

    Heads consume an :class:`ImaginedExecution` and return flat N-row tensors;
    callers restore their original leading batch dimensions. The resolved
    calls are the same terms the physical environment runs — the task is
    their simulator-free evaluation. ``compile_heads`` compiles the
    tensor-only methods in place, once per owner.
    """

    def __init__(  # noqa: PLR0913
        self,
        policy_call: ObservationHeadCall,
        value_call: ObservationHeadCall,
        goal_call: ObservationHeadCall,
        reward_call: RewardHeadCall,
        soft_call: TerminationTermCall,
        observation_spec: ObservationSpec,
        action_space: Box,
        goal_frames: int,
        dt: float,
        reward_weight: float,
        world_context: WorldContext,
    ) -> None:
        self.policy_call = policy_call
        self.value_call = value_call
        self.goal_call = goal_call
        self.reward_call = reward_call
        self.soft_call = soft_call
        self.observation_spec = observation_spec
        self.action_space = action_space
        self.goal_frames = goal_frames
        self.dt = dt
        self.reward_weight = reward_weight
        self.world_context = world_context

    @property
    def action_dim(self) -> int:
        return self.action_space.shape[0]

    @property
    def observation_dim(self) -> int:
        """Width of one policy observation frame, before history stacking."""
        return self.observation_spec.policy.frame_space.shape[0]

    @property
    def critic_observation_dim(self) -> int:
        """Width of one critic observation frame, before history stacking."""
        return self.observation_spec.value_or_policy.frame_space.shape[0]

    @property
    def goal_dim(self) -> int:
        """Total width of the configured multi-frame goal."""
        return self.observation_spec["goal"].space.shape[0]

    def observation(self, execution: ImaginedExecution) -> torch.Tensor:
        return self.policy_call.invoke(execution.context, sim_states=execution.sim_states)

    def reward(self, execution: ImaginedExecution) -> torch.Tensor:
        return (
            self.reward_call.invoke(execution.context, sim_states=execution.sim_states).to(torch.float32)
            * self.reward_weight
            * self.dt
        )

    def soft_termination(self, execution: ImaginedExecution) -> torch.Tensor:
        return self.soft_call.invoke(execution.context, sim_states=execution.sim_states)

    def critic_observation(self, execution: ImaginedExecution) -> torch.Tensor:
        return self.value_call.invoke(execution.context, sim_states=execution.sim_states)

    def goal(self, execution: ImaginedExecution) -> torch.Tensor:
        """Evaluate goals from the supplied imagined execution context."""
        return self.goal_call.invoke(execution.context, sim_states=execution.sim_states)

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor:
        return self.world_context.normalize(context)

    def compile_heads(
        self, *, all_heads: bool = True, value_heads: bool = False, policy_observation: bool = False
    ) -> None:
        """Compile the selected tensor-only heads once per task."""
        if all_heads or policy_observation:
            # Explicit observation compilation preserves the task's random sequence.
            options = {"fallback_random": True} if policy_observation else None
            self.observation = torch.compile(self.observation, dynamic=False, options=options)
        if all_heads or value_heads:
            self.reward = torch.compile(self.reward, dynamic=False)
            self.soft_termination = torch.compile(self.soft_termination, dynamic=False)
            self.critic_observation = torch.compile(self.critic_observation, dynamic=False)
        if all_heads:
            self.goal = torch.compile(self.goal, dynamic=False)
            self.normalize_context = torch.compile(self.normalize_context, dynamic=False)


class ImaginedTask:
    """The simulator-free task: :class:`TaskHeads` plus its input binding.

    Callers bind inputs through ``contexts`` and evaluate quantities or read
    metadata through ``heads``. The task owns both and the world-model
    wiring artifacts (world state/context, imagination term); the caller
    chooses the variant (``cfg.for_imagined()`` for the learner's imagination
    program) before construction — assembly itself never applies one.
    """

    def __init__(self, cfg: SuperMimicEnvCfg, device: str) -> None:
        self.perception = cfg.perception
        if self.perception is not None:
            names = {field.name for field in self.perception.storage_fields}
            cfg = copy(cfg)
            cfg.observations = {k: group for k, group in cfg.observation_group_cfgs().items() if k not in names}
        self.reference_action = cfg.reference_action
        self.build_policy = cfg.build_policy
        with torch.device(device):
            if cfg.shared_cfgs():
                raise ValueError("ImaginedTask does not support shared data: rollout rows have no shared-data binding.")
            cfg.validate_goal_frames()
            if not cfg.world_model_state or cfg.imagination is None or cfg.soft_termination is None:
                raise ValueError("MBRL configuration requires world_model_state, imagination and soft_termination")
            commands: dict[str, CommandTerm] = {}
            build = BuildContext(cfg=cfg, actions={}, commands=commands, model=None, num_envs=1, seed=0)
            for name, command_cfg in cfg.command_cfgs().items():
                commands[name] = command_cfg(build)
            action_cfgs = cfg.action_cfgs()
            action_simbindings = {
                name: collect_action_simbindings(action, context=f"action.{name}")
                for name, action in action_cfgs.items()
            }
            for name, declarations in action_simbindings.items():
                for key, value in declarations.items():
                    if isinstance(value, SimDataQuery):
                        raise ValueError(f"imagination.action.{name}.{key}: simulator Query is unavailable.")
                    if isinstance(value, SimModelDeclaration):
                        raise ValueError(
                            f"imagination.action.{name}.{key}: model input requires a compiled scene model."
                        )
            # Factories see the configured terms at build time. Rollouts only bind
            # raw samples; no processing callbacks or simulator writes run here.
            actions = {}
            spaces = []
            action_slices: dict[str, slice] = {}
            action_offset = 0
            for name, action in action_cfgs.items():
                model: dict[str, torch.Tensor] = {}
                space = action.action_space(model=model)
                actions[name] = build_action(action, build, model=model, name=name, space=space)
                spaces.append(space)
                action_width = space.shape[0]
                action_slices[name] = slice(action_offset, action_offset + action_width)
                action_offset += action_width

            context = BuildContext(cfg=cfg, actions=actions, commands=commands, model=None, num_envs=1, seed=0)
            world_state = WorldStateManager({name: term(context) for name, term in cfg.world_model_state.items()})
            world_context = WorldContext({name: term(context) for name, term in cfg.world_model_context.items()})
            imagination: ImaginationTerm = cfg.imagination(context)
            contexts = ImaginationContextFactory(
                imagination, world_state, world_context, action_slices, cfg.ctrl_dt, cfg.reference_command
            )
            terms = assemble_observation_terms(cfg, context)
            for group_name, group_terms in terms.items():
                for name, term in group_terms.items():
                    if isinstance(term.dispatch, ObservationRuntime):
                        raise ValueError(f"MBRL cannot reconstruct private observation state: {group_name}.{name}")
            initial_frame = torch.zeros(1, dtype=torch.long)
            initial_state = imagination.initial_state(initial_frame)
            self.dynamics_context_dim = world_context.dynamics_size
            if imagination.dynamics_probes:
                initial = world_state.unpack(initial_state)
                initial_context = torch.zeros(1, world_context.size)
                bound_probes = tuple(bind_dynamics_probe(probe) for probe in imagination.dynamics_probes)
                self.dynamics_context_dim += sum(probe(initial, initial_context).shape[-1] for probe in bound_probes)
            inference_context = contexts.context(
                initial_frame,
                state=initial_state,
                action=torch.zeros(1, action_offset),
                previous=torch.zeros(1, action_offset),
                xi=world_context.center.unsqueeze(0),
            )
            query_keys = contexts.query_keys
            groups = create_observation_groups(
                cfg,
                inference_context.context,
                resolve_observation_calls(terms, query_keys),
                sim_states=inference_context.sim_states,
            )
            for name in ("policy", "value", "goal"):
                if name not in groups:
                    raise ValueError(f"MBRL requires observation group {name!r}")
            for name, group in groups.items():
                # Only frame-major group histories can be reconstructed from
                # replay and advanced one frame at a time during imagination.
                if (
                    len(group.terms) > 1
                    and any(term.history_length > 1 for term in group.terms)
                    and len(group.output_shape) != 2
                ):
                    raise ValueError(
                        f"MBRL imagined observations do not support mixed or term-major multi-term history: {name!r}"
                    )
            if any(term.history_length > 1 for term in groups["goal"].terms):
                raise ValueError("MBRL goal observation must not contain temporal history")
            if len(groups["goal"].output_shape) != 1:
                raise ValueError("MBRL goal observation must be flat")
            action_space = Box(
                np.concatenate([space.low for space in spaces]),
                np.concatenate([space.high for space in spaces]),
                dtype=np.float32,
            )
            observation_spec = ObservationSpec(groups={name: group.observation_spec for name, group in groups.items()})
            resolver = RLManagerTermResolver(query_keys)

            def observation(group_name: str) -> ObservationHeadCall:
                group = groups[group_name]
                calls = tuple((entry.call, entry.size) for entry in group.terms)
                return ObservationHeadCall(calls, group.size)

            reward_cfgs = cfg.reward_cfgs()
            rewards = create_reward_terms(reward_cfgs, context)
            stateful = [name for name, term in rewards.items() if isinstance(term.dispatch, RewardRuntime)]
            if stateful:
                raise ValueError(f"ImaginedTask does not support stateful reward terms: {', '.join(stateful)}")
            calls = tuple(
                (resolver.resolve_reward(name, term), reward_cfgs[name].weight) for name, term in rewards.items()
            )

            self.heads = TaskHeads(
                policy_call=observation("policy"),
                value_call=observation("value"),
                goal_call=observation("goal"),
                reward_call=RewardHeadCall(calls),
                soft_call=resolver.resolve_termination("soft", cfg.soft_termination(context)),
                observation_spec=observation_spec,
                action_space=action_space,
                goal_frames=cfg.goal_frames,
                dt=cfg.ctrl_dt,
                reward_weight=1.0,
                world_context=world_context,
            )
            self.contexts = contexts
            self.world_state = world_state
            self.world_context = world_context
            self.imagination = imagination
