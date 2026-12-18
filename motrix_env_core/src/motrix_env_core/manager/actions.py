# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, get_type_hints

import gymnasium as gym
import numpy as np
import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.write import SimWrite


@dataclass(frozen=True, slots=True)
class ActionState:
    """Manager-owned raw-action history shared by every action type.

    Array fields are zero-copy torch tensors over host-owned numpy arenas, so
    host code may write through ``tensor.numpy()`` views while kernels write
    through the tensors — both see one backing buffer.

    Attributes:
        action_queue: Raw policy actions, host ``(N, W, A)`` and kernel
            lane ``(W, A)``; ``W >= 2`` retains current and previous actions.
        action_ptr: Shared one-element integer cursor holding the current
            slot. Only the manager advances it; partial reset leaves it intact.
    """

    action_queue: torch.Tensor
    action_ptr: torch.Tensor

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


class ActionTerm(abc.ABC):
    """Extensible host-side action pipeline with kernel-bound state."""

    action_space: gym.spaces.Box
    state: ActionState

    def __init__(self) -> None:
        self.sim: dict[str, torch.Tensor] = {}

    def _bind(self, sim: dict[str, torch.Tensor], num_envs: int, seed: int, *, history_length: int = 2) -> None:
        """Framework-owned raw policy action history allocation."""
        self.sim = sim
        size = self.action_space.shape[0]
        self.state = ActionState(
            torch.zeros((num_envs, history_length, size)),
            torch.zeros(1, dtype=torch.int64),
        )

    def process_actions(self, actions: torch.Tensor) -> None:
        """Record raw tensor actions and process one batched action slice.

        Cursor arithmetic and the history write stay on tensors so compiled
        pre-physics kernels trace the ring push without a host sync. Actions
        are borrowed read-only: callbacks must not mutate the caller tensor.
        Components own any processed state they actually need.
        """
        state = self.state
        queue = state.action_queue
        width = queue.shape[1]
        ptr = (state.action_ptr + 1) % width
        state.action_ptr.copy_(ptr)
        index = ptr.view(1, 1, 1).expand(queue.shape[0], 1, queue.shape[-1])
        state.action_queue.scatter_(1, index, actions.unsqueeze(1))
        self._process(actions)

    def _process(self, actions: torch.Tensor) -> None:
        """Fill declared simulator writes once per policy step from read-only actions."""

    def reset(self, env_ids: torch.Tensor) -> None:
        """Clear raw history and reset action-specific state for selected rows."""
        self.state.action_queue.index_fill_(0, env_ids, 0.0)
        self._reset(env_ids)

    def _reset(self, env_ids: torch.Tensor) -> None:
        """Reset action-specific state for selected environment rows."""


def _validate_action_function(
    function: Callable[..., None | gym.spaces.Box], *, name: str, is_space: bool = False
) -> None:
    """Validate functional callbacks once, before simulator dependencies bind."""
    if not inspect.isfunction(function):
        raise TypeError(f"{name} must be an ordinary Python function, not a callable class or bound method.")
    if (
        inspect.iscoroutinefunction(function)
        or inspect.isgeneratorfunction(function)
        or inspect.isasyncgenfunction(function)
    ):
        raise TypeError(f"{name} must be a synchronous function, not a coroutine or generator.")
    parameters = tuple(inspect.signature(function).parameters.values())
    expected = (Mapping[str, torch.Tensor],) if is_space else (torch.Tensor, Mapping[str, torch.Tensor])
    if len(parameters) != len(expected) or any(
        parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for parameter in parameters
    ):
        signature = "(sim)" if is_space else "(actions_or_env_ids, sim)"
        raise TypeError(f"{name} must take exactly the positional parameters {signature}.")
    annotations = get_type_hints(function, include_extras=True)
    for parameter, annotation in zip(parameters, expected, strict=True):
        if annotations.get(parameter.name) != annotation:
            raise TypeError(f"{name} parameter {parameter.name!r} must be annotated as {annotation}.")
    return_type = gym.spaces.Box if is_space else type(None)
    if annotations.get("return") is not return_type:
        raise TypeError(f"{name} must annotate its return as {'gym.spaces.Box' if is_space else 'None'}.")


class FuncActionTerm(ActionTerm):
    """Compose typed numerical functions with manager-owned raw action history.

    Functions receive the same fixed-key simulator mapping as native action
    terms. Space functions run after model leaves bind, before read/write views.
    """

    def __init__(
        self,
        *,
        process: Callable[[torch.Tensor, Mapping[str, torch.Tensor]], None] | None = None,
        action_space: gym.spaces.Box | Callable[[Mapping[str, torch.Tensor]], gym.spaces.Box],
        reset: Callable[[torch.Tensor, Mapping[str, torch.Tensor]], None] | None = None,
    ) -> None:
        super().__init__()
        if process is not None:
            _validate_action_function(process, name="FuncActionTerm.process")
        if reset is not None:
            _validate_action_function(reset, name="FuncActionTerm.reset")
        if not isinstance(action_space, gym.spaces.Box):
            _validate_action_function(action_space, name="FuncActionTerm.action_space", is_space=True)
        self._process_function = process
        self._reset_function = reset
        self._space = action_space

    @property
    def action_space(self) -> gym.spaces.Box:
        if not isinstance(self._space, gym.spaces.Box):
            self._space = self._space(self.sim)
        return self._space

    def _process(self, actions: torch.Tensor) -> None:
        if self._process_function is not None:
            self._process_function(actions, self.sim)

    def _reset(self, env_ids: torch.Tensor) -> None:
        if self._reset_function is not None:
            self._reset_function(env_ids, self.sim)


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
    def __call__(self, ctx: BuildContext) -> ActionTerm:
        """Construct one runtime; the framework binds its declared inputs."""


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
        sim_model_params: Mapping[str, dict[str, Any]],
    ) -> None:
        self.actuators = self._resolve_actuators(cfgs, entity_map)
        self.terms: dict[str, ActionTerm] = {}
        for name, cfg in cfgs.items():
            if type(cfg.history_length) is not int or cfg.history_length < 2:
                raise ValueError(f"action.{name}.history_length must be an integer >= 2, got {cfg.history_length!r}.")
            term = cfg(build_context)
            if not isinstance(term, ActionTerm):
                raise TypeError(f"Manager action {name!r} config must return an ActionTerm.")
            self.terms[name] = term
            term._bind(
                sim_model_params[name], build_context.num_envs, build_context.seed, history_length=cfg.history_length
            )
        self.space, self.slices = self._build_action_space()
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

    def _build_action_space(self):
        lows, highs, slices = [], [], {}
        offset = 0
        for name, term in self.terms.items():
            space = term.action_space
            if not isinstance(space, gym.spaces.Box):
                raise TypeError(f"Manager action {name!r} must produce a gym.spaces.Box.")
            if len(space.shape) != 1 or space.shape[0] <= 0:
                raise ValueError(f"Manager action {name!r} space must have a non-empty one-dimensional shape.")
            if space.dtype != np.dtype(np.float32):
                raise TypeError(f"Manager action {name!r} space dtype must be float32, got {space.dtype}.")
            size = space.shape[0]
            slices[name] = slice(offset, offset + size)
            lows.append(space.low)
            highs.append(space.high)
            offset += size
        return gym.spaces.Box(np.concatenate(lows), np.concatenate(highs), dtype=np.float32), slices

    def process_actions(self, actions: torch.Tensor) -> None:
        """Advance raw action history and process callbacks once per policy step."""
        for name, term in self.terms.items():
            term.process_actions(actions[:, self.slices[name]])

    def reset(self, env_ids: torch.Tensor) -> None:
        for term in self.terms.values():
            term.reset(env_ids)


__all__ = ["ActionManager", "ActionTermLayout"]
