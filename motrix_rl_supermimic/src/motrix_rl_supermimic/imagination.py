# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Framework-owned imagination context assembly over task-owned derivation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionHistory, ActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.sim.read import SimDataQuery
from motrix_rl_supermimic.world_context import WorldContext
from motrix_rl_supermimic.world_state import WorldState, WorldStateManager, map_state


class TaskMirror(Protocol):
    """Task symmetry used together for world-model window augmentation."""

    def state(self, state: torch.Tensor) -> torch.Tensor: ...

    def action(self, action: torch.Tensor) -> torch.Tensor: ...

    def context(self, context: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class ReferenceView:
    """The reference contract numerical terms may read from ``ctx.commands["reference"]``.

    Live reference commands expose the same fields with the same semantics;
    imagination synthesizes this view so the identical term functions run in
    physics and imagination without task-authored mirrors or bindings.

    Tasks can bind their decoded state and derived tensors in a typed subclass.
    """

    frame: torch.Tensor
    context: torch.Tensor
    command: torch.Tensor


@dataclass(frozen=True)
class ContextProbe:
    """Explicitly mark a dynamics probe that consumes ``(state, context)``."""

    fn: Callable[[WorldState, torch.Tensor], torch.Tensor]


DynamicsProbe = Callable[[WorldState], torch.Tensor] | ContextProbe


def bind_dynamics_probe(probe: DynamicsProbe) -> Callable[[WorldState, torch.Tensor], torch.Tensor]:
    """Normalize plain ``(state)`` probes and explicit :class:`ContextProbe` entries."""
    if isinstance(probe, ContextProbe):
        return probe.fn
    return lambda state, _context: probe(state)


@dataclass(kw_only=True)
class ImaginationTerm(ABC):
    """Simulator-free task derivation owned by one build."""

    # Pure, differentiable features of the current decoded state (and optional
    # normalized episode context), in model input order. Probes borrow task
    # resources and need no replay fields or prediction targets.
    dynamics_probes: tuple[DynamicsProbe, ...] = ()
    state_dependent_goal: bool = False
    mirror: TaskMirror | None = None
    evaluation_metadata: dict[str, str | int | float] = field(default_factory=dict)
    return_normalizer: float | None = None

    @abstractmethod
    def initial_state(self, frame: torch.Tensor) -> torch.Tensor:
        """Return valid canonical physical states for standalone observation probing.

        The task owns the state geometry (including valid rotations). Construction
        probes a single reference frame without creating a simulator.
        """
        raise NotImplementedError

    @abstractmethod
    def goals(self, frame: torch.Tensor) -> torch.Tensor:
        """Derive the reference goal vector for each frame index."""
        raise NotImplementedError

    def derive(self, state: WorldState) -> dict[str, torch.Tensor]:
        """Compute batched evaluation inputs once, independent of trajectory layout."""
        return {}

    def reference_view(
        self, frame: torch.Tensor, context: torch.Tensor, state: WorldState, derived: dict[str, torch.Tensor]
    ) -> ReferenceView:
        """Policy-only calls bind decoded states without evaluation-only inputs."""
        return ReferenceView(frame, context, self.goals(frame))

    @abstractmethod
    def valid_starts(self, frame: torch.Tensor, horizon: int) -> torch.Tensor:
        """Return which reference frames support the requested imagined horizon."""
        raise NotImplementedError


@dataclass(frozen=True)
class _ImaginedAction(ActionTerm):
    """Replay provides only two raw samples, not physical action processing state."""

    raw_history: ActionHistory = field(init=True, kw_only=True)

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        raise RuntimeError("Imagination only supports reading raw action history, not processing actions.")


@dataclass(frozen=True)
class ImaginedExecution:
    """One standalone invocation's manager state and independent physical inputs."""

    context: ManagerContext
    sim_states: Mapping[str, torch.Tensor]


class ImaginationContextFactory:
    """Build one flat Manager context shared by all numerical rollout heads.

    The reference follows the :class:`ReferenceView` contract; simulator views
    come from the world state's :meth:`WorldStateManager.views` (the inverse of
    capture). Action terms expose only the current and previous raw samples,
    preserving gradients through both. Physical processing state and older
    history cannot be reconstructed from replay. No mutable contexts are cached.

    Besides imagination rollouts, :meth:`context` is the framework's general
    standalone-context builder: any consumer outside the manager env (batch
    evaluators, exported inference) that can supply the flat world state,
    context, and action tensors runs the identical numerical terms through it.
    """

    def __init__(
        self,
        term: ImaginationTerm,
        world_state: WorldStateManager,
        world_context: WorldContext,
        action_slices: Mapping[str, slice],
        dt: float,
        reference_command: str,
    ) -> None:
        self.reference_command = reference_command
        self.term = term
        self.world_state = world_state
        self.world_context = world_context
        self.action_slices = dict(action_slices)
        self.action_dim = sum(part.stop - part.start for part in self.action_slices.values())
        self.dt = dt
        self._query_keys: dict[SimDataQuery, str] | None = None

    @property
    def query_keys(self) -> Mapping[SimDataQuery, str]:
        """Bindings established by the first real world-state view evaluation."""
        if self._query_keys is None:
            raise RuntimeError("Imagination query bindings require an initial context with world state")
        return self._query_keys

    def context(
        self,
        frame: torch.Tensor,
        *,
        state: torch.Tensor,
        action: torch.Tensor,
        previous: torch.Tensor,
        xi: torch.Tensor,
    ) -> ImaginedExecution:
        """Assemble raw tensors into a runnable Manager context.

        ``action`` lands in the slot ``ActionTerm.current()`` returns — it is
        the action the observation terms should see, typically the last applied
        one — while ``previous`` fills the history slot behind it.
        """
        frame = frame.reshape(-1)
        n = frame.numel()
        state = state.reshape(n, self.world_state.size)
        xi = xi.reshape(n, self.world_context.size)
        action = action.reshape(n, self.action_dim)
        previous = previous.reshape(n, self.action_dim)
        decoded = self.world_state.unpack(state)
        return self._bind(frame, xi, decoded, self.term.derive(decoded), action, previous)

    def policy_context(
        self, state: WorldState, frame: torch.Tensor, xi: torch.Tensor, action: torch.Tensor, previous: torch.Tensor
    ) -> ImaginedExecution:
        """Bind online observations without computing reward/critic-only derivations."""
        return self._bind(frame, xi, state, {}, action, previous)

    def trajectory(
        self,
        frames: torch.Tensor,
        states: WorldState,
        action: torch.Tensor,
        previous: torch.Tensor,
        xi: torch.Tensor,
        normalized: torch.Tensor,
    ) -> tuple[ImaginedExecution, ImaginedExecution]:
        """Use all time-major rows for the critic and only transition endpoints for rewards."""
        batch = frames.numel() - action.shape[0]
        full = map_state(lambda x: x.flatten(0, 1), states)
        derived = self.term.derive(full)
        endpoints = map_state(lambda x: x[batch:], full)
        reward = self._bind(frames[batch:], xi, endpoints, {k: v[batch:] for k, v in derived.items()}, action, previous)
        zeros = action.new_zeros((frames.numel(), self.action_dim))
        critic = self._bind(frames, normalized, full, derived, zeros, zeros)
        return reward, critic

    def _bind(
        self,
        frame: torch.Tensor,
        xi: torch.Tensor,
        state: WorldState,
        derived: dict[str, torch.Tensor],
        action: torch.Tensor,
        previous: torch.Tensor,
    ) -> ImaginedExecution:
        reference = self.term.reference_view(frame, xi, state, derived)
        actions = self._actions(action, previous)
        views = self.world_state.views(state)
        if self._query_keys is None:
            self._query_keys = {query: f"imagination.views[{index}]" for index, query in enumerate(views)}
        if len(views) != len(self._query_keys):
            raise ValueError("World-state simulator view queries changed after imagination binding")
        sim_states = {}
        for query, view in views.items():
            if query not in self._query_keys:
                raise ValueError(f"World-state simulator view query {query!r} has no imagination binding")
            sim_states[self._query_keys[query]] = view
        return self._assemble(reference.frame, actions, {self.reference_command: reference}, sim_states)

    def _actions(self, action: torch.Tensor, previous: torch.Tensor) -> dict[str, ActionTerm]:
        return {
            name: _ImaginedAction(
                raw_history=ActionHistory(
                    torch.stack((previous[..., part], action[..., part]), 1),
                    torch.ones(1, dtype=torch.long, device=action.device),
                )
            )
            for name, part in self.action_slices.items()
        }

    def reference_context(self, frame: torch.Tensor) -> ImaginedExecution:
        frame = frame.reshape(-1)
        empty = frame.new_empty((frame.numel(), 0), dtype=torch.float32)
        reference = ReferenceView(frame, empty, self.term.goals(frame))
        return self._assemble(frame, {}, {self.reference_command: reference}, {})

    def _assemble(
        self,
        frame: torch.Tensor,
        actions: Mapping[str, ActionTerm],
        commands: Mapping[str, ReferenceView],
        sim_states: Mapping[str, torch.Tensor],
    ) -> ImaginedExecution:
        n = frame.numel()
        device = frame.device
        context = RLManagerContext(
            env_id=torch.arange(n, device=device),
            actions=actions,
            commands=commands,
            metrics={},
            dt=self.dt,
            sim_reset_requested=torch.zeros(n, 1, dtype=torch.bool, device=device),
            terminated=torch.zeros(n, dtype=torch.bool, device=device),
            truncated=torch.zeros(n, dtype=torch.bool, device=device),
            sim_failed=torch.zeros(n, dtype=torch.bool, device=device),
            episode_steps=torch.zeros(n, dtype=torch.int64, device=device),
            common_steps=torch.zeros((), dtype=torch.int64, device=device),
            max_episode_steps=0,
            # The standalone context has no reward total to mirror; the
            # imagined reward is returned by the task heads, not written
            # into the context.
            reward=torch.zeros(n, dtype=torch.float32, device=device),
            rand=RandomSource(),
        )
        return ImaginedExecution(context, sim_states)


@configclass
class ImaginationCfg(ABC):
    @abstractmethod
    def __call__(self, ctx: BuildContext) -> ImaginationTerm:
        raise NotImplementedError
