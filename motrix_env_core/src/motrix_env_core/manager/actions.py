# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
from collections.abc import Mapping
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.kernel_data import validate_kernel_data
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.write import SimWrite


@dataclass(frozen=True, slots=True)
class ActionHistory:
    """Manager-owned raw-action history shared by every action type.

    Only the manager advances the shared cursor. Partial reset clears selected
    rows without moving it or changing other environments' history.
    """

    action_queue: torch.Tensor  # (num_envs, history_length, action_dim)
    action_ptr: torch.Tensor  # (1,)

    def _push(self, actions: torch.Tensor) -> None:
        # Tensor cursor arithmetic keeps the pre-physics graph free of host syncs.
        queue = self.action_queue
        self.action_ptr.copy_((self.action_ptr + 1) % queue.shape[1])
        index = self.action_ptr.view(1, 1, 1).expand(queue.shape[0], 1, queue.shape[-1])
        queue.scatter_(1, index, actions.unsqueeze(1))

    def history(self, offset: int) -> torch.Tensor:
        """Gather raw actions ``offset`` control steps ago, counting the current step as zero.

        Unfilled slots are zero. Keep the cursor on tensors so compiled terms
        can read history without synchronizing with the host.
        """
        queue = self.action_queue
        width = queue.shape[1]
        if type(offset) is not int or not 0 <= offset < width:
            raise ValueError(f"Action history offset must be an integer in [0, {width}), got {offset!r}.")
        slot = (self.action_ptr - offset) % width if offset else self.action_ptr
        index = slot.view(1, 1, 1).expand(queue.shape[0], 1, queue.shape[-1])
        return queue.gather(1, index).squeeze(1)

    def current(self) -> torch.Tensor:
        """Return the current raw actions."""
        return self.history(0)

    def previous(self) -> torch.Tensor:
        """Return the previous raw actions."""
        return self.history(1)


@dataclass(frozen=True)
class ActionTermLayout:
    """Resolved action term placement in the merged action vector."""

    name: str
    input_slice: slice
    actuator_names: tuple[str, ...] | None


@dataclass(frozen=True)
class ActionTerm(abc.ABC):
    """Live kernel data shared by the action pipeline and numerical consumers.

    The framework installs history before publication and binds live read/write
    views in ``sim``. Subclasses declare only their own numerical fields.
    """

    raw_history: ActionHistory = field(init=False, repr=False, compare=False)
    sim: dict[str, torch.Tensor] = field(default_factory=dict, init=False, repr=False, compare=False)

    def current(self) -> torch.Tensor:
        return self.raw_history.current()

    def previous(self) -> torch.Tensor:
        return self.raw_history.previous()

    def history(self, offset: int) -> torch.Tensor:
        return self.raw_history.history(offset)

    @abc.abstractmethod
    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        """Fill declared writes from borrowed read-only actions before physics.

        The live context counts previously completed control steps. This term's
        history includes the current action; later terms have not run yet.
        """

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset action-specific state after the manager clears selected history rows."""


@configclass(kw_only=True)
class ActionCfg(abc.ABC):
    """Configuration that creates one environment-local action term."""

    actuators: ActuatorSelector | None = ActuatorSelector("robot")
    history_length: int = 2
    """Raw policy action frames to retain, including the current frame (minimum two)."""

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        """Declare model inputs, live reads, and writes for this action."""
        return {}

    @abc.abstractmethod
    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        """Describe the raw policy input using borrowed, read-only nominal model inputs."""

    @abc.abstractmethod
    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        """Build the numerical term from the same read-only model inputs."""


@configclass
class ManagerActionsCfg:
    """Typed declaration group for one environment's action terms."""

    def to_dict(self) -> dict[str, ActionCfg]:
        """Return action configs keyed by their declaration names."""
        return manager_group_to_dict(self, ManagerActionsCfg, ActionCfg, label="action")


def collect_action_simbindings(
    cfg: ActionCfg, *, context: str
) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
    """Capture and validate host declarations before constructing the action."""
    declarations = cfg.simbinding
    if not isinstance(declarations, dict):
        raise TypeError(f"{context}: simbinding must be a dict.")
    declarations = dict(declarations)
    for key, value in declarations.items():
        if not isinstance(key, str) or not key:
            raise TypeError(f"{context}: simbinding keys must be non-empty strings, got {key!r}.")
        if not isinstance(value, (SimModelDeclaration, SimDataQuery, SimWrite)):
            raise TypeError(
                f"{context}.{key}: expected SimModelDeclaration, SimDataQuery, or SimWrite; got {type(value).__name__}."
            )
    return declarations


def build_action(
    cfg: ActionCfg, ctx: BuildContext, *, model: Mapping[str, torch.Tensor], name: str, space: gym.spaces.Box
) -> ActionTerm:
    """Materialize one action for a manager or a simulator-free task builder."""
    if type(cfg.history_length) is not int or cfg.history_length < 2:
        raise ValueError(f"action.{name}.history_length must be an integer >= 2, got {cfg.history_length!r}.")
    if not isinstance(space, gym.spaces.Box):
        raise TypeError(f"Manager action {name!r} must produce a gym.spaces.Box.")
    if len(space.shape) != 1 or space.shape[0] <= 0:
        raise ValueError(f"Manager action {name!r} space must have a non-empty one-dimensional shape.")
    if space.dtype != np.dtype(np.float32):
        raise TypeError(f"Manager action {name!r} space dtype must be float32, got {space.dtype}.")
    term = cfg(ctx, model=model)
    if not isinstance(term, ActionTerm):
        raise TypeError(f"Manager action {name!r} config must return an ActionTerm.")
    history = ActionHistory(
        torch.zeros((ctx.num_envs, cfg.history_length, space.shape[0])),
        torch.zeros(1, dtype=torch.int64),
    )
    # Bind framework-owned history once, before publishing the frozen term.
    # Keep the factory's instance and all its borrowed tensor views intact.
    object.__setattr__(term, "raw_history", history)
    validate_kernel_data(term, context=f"action.{name}")
    return term


class ActionManager:
    """Build and execute the configured manager action terms.

    The environment binds program-owned output buffers to each term and fuses
    processing and step events once per policy step. The merged
    writes remain held during the backend's native batched physics substeps;
    action callbacks are not invoked per physics substep.
    """

    def __init__(
        self,
        cfgs: dict[str, ActionCfg],
        build_context: BuildContext,
        entity_map: SceneEntityMap,
        sim_model_params: Mapping[str, Mapping[str, torch.Tensor]],
    ) -> None:
        self.actuators = self._resolve_actuators(cfgs, entity_map)
        self.terms: dict[str, ActionTerm] = {}
        self.slices: dict[str, slice] = {}
        lows, highs = [], []
        offset = 0
        for name, cfg in cfgs.items():
            model = sim_model_params[name]
            space = cfg.action_space(model=model)
            self.terms[name] = build_action(cfg, build_context, model=model, name=name, space=space)
            size = space.shape[0]
            self.slices[name] = slice(offset, offset + size)
            lows.append(space.low)
            highs.append(space.high)
            offset += size
        self.space = gym.spaces.Box(np.concatenate(lows), np.concatenate(highs), dtype=np.float32)
        self.layout = tuple(ActionTermLayout(name, self.slices[name], self.actuators[name]) for name in self.terms)

    @staticmethod
    def _resolve_actuators(
        cfgs: dict[str, ActionCfg],
        entity_map: SceneEntityMap,
    ) -> dict[str, tuple[str, ...] | None]:
        routes: dict[str, tuple[str, ...] | None] = {}
        owners: dict[str, str] = {}
        for term_name, cfg in cfgs.items():
            if cfg.actuators is None:
                routes[term_name] = None
                continue
            names = cfg.actuators.resolve(entity_map, context=f"action.{term_name}.actuators")
            if not names:
                raise ValueError(f"Manager action {term_name!r} actuator route must not be empty.")
            for actuator_name in names:
                if actuator_name in owners:
                    raise ValueError(
                        f"Manager actions {owners[actuator_name]!r} and {term_name!r} both control "
                        f"actuator {actuator_name!r}."
                    )
                owners[actuator_name] = term_name
            routes[term_name] = names
        return routes

    def process_actions(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        """Advance raw action history and process callbacks once per policy step."""
        for name, term in self.terms.items():
            inputs = actions[:, self.slices[name]]
            term.raw_history._push(inputs)
            term.process(ctx, inputs)

    def reset(self, env_ids: torch.Tensor) -> None:
        for term in self.terms.values():
            term.raw_history.action_queue.index_fill_(0, env_ids, 0.0)
            term.reset(env_ids)


__all__ = ["ActionManager", "ActionTermLayout"]
