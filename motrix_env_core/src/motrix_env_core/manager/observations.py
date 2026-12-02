# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import numbers
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from motrix_env_core.array.env import EnvObs, FinalObs
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.terms import BaseTerm, canonicalize_term_args
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec, append_observation, repeat_observation

if TYPE_CHECKING:
    from motrix_env_core.manager.env import ManagerBasedEnvCfg


@configclass(kw_only=True)
class ObservationTermCfg(abc.ABC):
    """Configuration that creates one environment-local observation term."""

    history_length: int = 0
    flatten_history_dim: bool = True

    @abc.abstractmethod
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        """Assemble the runtime term (dispatch plus static arguments)."""


@dataclass(frozen=True, slots=True, init=False)
class ObsTerm(BaseTerm):
    """Pure observation dispatch with a fixed output width.

    Read context and write only the supplied output, except observation noise
    may consume the default Torch stream through ctx.rand. Do not advance
    history or commands: truncated steps may observe again before reset.
    """

    size: int

    def __init__(self, size: int, dispatch: Callable[..., Any], *args: Any) -> None:
        object.__setattr__(self, "size", size)
        BaseTerm.__init__(self, dispatch, *args)

    def __post_init__(self) -> None:
        BaseTerm.__post_init__(self)
        if not isinstance(self.size, numbers.Integral) or isinstance(self.size, (bool, np.bool_)):
            raise TypeError("Observation term size must be an integer.")
        if self.size <= 0:
            raise ValueError("Observation term size must be positive.")


@configclass
class ManagerObservationGroupCfg:
    """Typed declaration group for one named observation group's terms."""

    history_length: int | None = None
    flatten_history_dim: bool = True

    def to_dict(self) -> dict[str, ObservationTermCfg]:
        """Return observation term configs keyed by their declaration names."""
        term_cfgs: dict[str, ObservationTermCfg] = {}
        for term_field in fields(self):
            term_cfg = getattr(self, term_field.name)
            if isinstance(term_cfg, ObservationTermCfg):
                term_cfgs[term_field.name] = term_cfg
        return term_cfgs


@configclass
class ManagerObservationsCfg:
    """Typed declaration groups for one environment's observation terms."""

    def to_dict(self) -> dict[str, ManagerObservationGroupCfg]:
        """Return observation groups keyed by their declaration names."""
        group_cfgs: dict[str, ManagerObservationGroupCfg] = {}
        for group_field in fields(self):
            group_name = group_field.name
            group_cfg = getattr(self, group_name)
            if not isinstance(group_cfg, ManagerObservationGroupCfg):
                raise TypeError(
                    f"Observation group {group_name!r} must be a ManagerObservationGroupCfg, "
                    f"got {type(group_cfg).__name__}."
                )
            group_cfgs[group_name] = group_cfg
        return group_cfgs


@dataclass(frozen=True)
class ObservationTermEntry:
    name: str
    term: ObsTerm
    size: int
    history_length: int = 0
    flatten_history_dim: bool = True

    @property
    def output_shape(self) -> tuple[int, ...]:
        if self.history_length == 0:
            return (self.size,)
        if self.flatten_history_dim:
            return (self.history_length * self.size,)
        return (self.history_length, self.size)


@dataclass(frozen=True)
class ObservationGroupEntry:
    name: str
    terms: tuple[ObservationTermEntry, ...]
    size: int

    @property
    def output_shape(self) -> tuple[int, ...]:
        return (*self.terms[0].output_shape[:-1], sum(term.output_shape[-1] for term in self.terms))

    @property
    def frame_history_length(self) -> int | None:
        """Uniform unflattened term windows share one chronological frame buffer."""
        first = self.terms[0]
        if first.history_length > 0 and all(
            not term.flatten_history_dim and term.history_length == first.history_length for term in self.terms
        ):
            return first.history_length
        return None

    @property
    def observation_spec(self) -> ObservationGroupSpec:
        if self.frame_history_length is not None:
            return ObservationGroupSpec(
                gym.spaces.Box(-np.inf, np.inf, (self.size,), dtype=np.float32),
                self.frame_history_length,
                flatten_history_dim=False,
            )
        if len(self.terms) == 1:
            term = self.terms[0]
            return ObservationGroupSpec(
                gym.spaces.Box(-np.inf, np.inf, (term.size,), dtype=np.float32),
                max(1, term.history_length),
                term.flatten_history_dim if term.history_length else True,
            )
        # Term-major windows cannot be transported as uniform group-frame histories.
        return ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, self.output_shape, dtype=np.float32))


def _validate_history_length(length: int, context: str) -> None:
    if not isinstance(length, numbers.Integral) or isinstance(length, (bool, np.bool_)):
        raise TypeError(f"{context} history_length must be an integer.")
    if length < 0:
        raise ValueError(f"{context} history_length must be non-negative.")


def create_observation_groups(
    cfg: ManagerBasedEnvCfg,
    ctx: BuildContext,
) -> dict[str, ObservationGroupEntry]:
    """Create and validate runtime observation terms grouped by output buffer."""
    groups: dict[str, ObservationGroupEntry] = {}
    for group_name, term_cfgs in cfg.observation_cfgs().items():
        entries = []
        group_size = 0
        group_cfg = cfg.observation_group_cfgs()[group_name]
        group_history = group_cfg.history_length if isinstance(group_cfg, ManagerObservationGroupCfg) else None
        if group_history is not None:
            _validate_history_length(group_history, f"Observation group {group_name!r}")
        for term_name, term_cfg in term_cfgs.items():
            created = term_cfg(ctx)
            if not isinstance(created, ObsTerm):
                raise TypeError(
                    f"Observation term {group_name}.{term_name} __call__() must return ObsTerm, "
                    f"got {type(created).__name__}."
                )
            term = ObsTerm(
                int(created.size),
                created.dispatch,
                *canonicalize_term_args(created.args, context=f"Observation term {group_name}.{term_name}"),
            )
            resolved_size = int(term.size)
            history_length = term_cfg.history_length if group_history is None else group_history
            flatten_history_dim = (
                group_cfg.flatten_history_dim
                if isinstance(group_cfg, ManagerObservationGroupCfg) and group_history is not None
                else term_cfg.flatten_history_dim
            )
            _validate_history_length(history_length, f"Observation term {group_name}.{term_name}")
            entries.append(ObservationTermEntry(term_name, term, resolved_size, history_length, flatten_history_dim))
            group_size += resolved_size
        if entries:
            prefix = entries[0].output_shape[:-1]
            if any(entry.output_shape[:-1] != prefix for entry in entries):
                raise ValueError(
                    f"Observation group {group_name!r} term outputs cannot concatenate along the last dimension: "
                    f"{[(entry.name, entry.output_shape) for entry in entries]}. "
                    "Use flattened histories or matching non-flattened history lengths."
                )
            groups[group_name] = ObservationGroupEntry(group_name, tuple(entries), group_size)
    if "policy" not in groups:
        raise ValueError("Manager environment config requires a 'policy' observation group.")
    return groups


__all__ = [
    "ObservationManager",
    "ManagerObservationGroupCfg",
    "ManagerObservationsCfg",
    "ObsTerm",
    "ObservationGroupEntry",
    "ObservationTermCfg",
    "ObservationTermEntry",
    "create_observation_groups",
]


@dataclass
class _SwapObsBuffer:
    """Alternate borrowed outputs so a transition can retain its starting obs."""

    slots: tuple[EnvObs, EnvObs]
    index: int = 0

    @property
    def current(self) -> EnvObs:
        return self.slots[self.index]

    def swap(self) -> None:
        self.index = 1 - self.index


class ObservationManager:
    """Own static groups, observation buffers, and episode-local history.

    Construction allocates all output storage and history from resolved groups
    and batch width. The assembly caller binds the numerical observation
    kernel after program construction, before any publication.
    Public environment results remain stacked; no separate frame API is exposed.
    """

    def __init__(self, groups: dict[str, ObservationGroupEntry], num_envs: int) -> None:
        self.groups = groups
        self.num_envs = num_envs
        self._frame_history_lengths = {name: group.frame_history_length for name, group in groups.items()}
        self.spec = ObservationSpec({name: group.observation_spec for name, group in groups.items()})
        self._frame_spec = ObservationSpec(
            {
                name: ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (group.size,), dtype=np.float32))
                for name, group in groups.items()
            }
        )
        self._history_reset = torch.ones(num_envs, dtype=torch.bool)
        self._stack_buffer = _SwapObsBuffer((self._zeros(self.spec), self._zeros(self.spec)))
        current_only = all(
            term.history_length <= 1 and (term.flatten_history_dim or term.history_length == 0)
            for group in groups.values()
            for term in group.terms
        )
        self._frame_buffer = (
            self._stack_buffer
            if current_only
            else _SwapObsBuffer((self._zeros(self._frame_spec), self._zeros(self._frame_spec)))
        )
        self._scratch = self._zeros(self._frame_spec)
        self._frame_history = {
            name: torch.zeros((num_envs, self._frame_history_lengths[name], group.size), dtype=torch.float32)
            for name, group in groups.items()
            if self._frame_history_lengths[name] is not None and self._frame_history_lengths[name] > 1
        }
        self._history = {
            (name, term.name): torch.zeros((num_envs, term.history_length, term.size), dtype=torch.float32)
            for name, group in groups.items()
            for term in group.terms
            if term.history_length > 1 and self._frame_history_lengths[name] is None
        }

    def bind_observe_kernel(self, observe_kernel: Callable[[EnvObs], None]) -> None:
        """Bind the compiled program's executor before the first publication."""
        self._observe_kernel = observe_kernel

    def _zeros(self, spec: ObservationSpec) -> EnvObs:
        return EnvObs(
            {
                name: torch.zeros((self.num_envs, *group.space.shape), dtype=torch.float32)
                for name, group in spec.groups.items()
            }
        )

    @property
    def observation(self) -> EnvObs:
        return self._stack_buffer.current

    @property
    def frame_output(self) -> EnvObs:
        """Current single-frame kernel write target, not a published read view."""
        return self._frame_buffer.current

    def begin_step(self) -> EnvObs:
        """Select the next borrowed output without advancing any history."""
        self._frame_buffer.swap()
        if self._stack_buffer is not self._frame_buffer:
            self._stack_buffer.swap()
        return self._stack_buffer.current

    def reset(self, env_ids: torch.Tensor) -> None:
        """Invalidate only episode-reset histories, not simulator-only resets."""
        self._history_reset[env_ids] = True

    def publish_reset(self, env_ids: torch.Tensor) -> None:
        """Repeat-fill explicit episode-reset lanes, leaving other rows untouched."""
        reset = env_ids
        self._observe_kernel(self._scratch)
        frame = self._scratch
        output = self._stack_buffer.current
        for name, group in self.groups.items():
            frame_history_length = self._frame_history_lengths[name]
            if frame_history_length is not None:
                window = repeat_observation(frame[name][reset], frame_history_length)
                if frame_history_length > 1:
                    self._frame_history[name][reset] = window
                output[name][reset] = window
                continue
            parts = []
            offset = 0
            for term in group.terms:
                values = frame[name][reset, offset : offset + term.size]
                offset += term.size
                window = repeat_observation(values, max(1, term.history_length))
                if term.history_length > 1:
                    self._history[name, term.name][reset] = window
                parts.append(self._term_output(term, window))
            output[name][reset] = torch.cat(parts, dim=-1)
        self._history_reset[env_ids] = False

    @staticmethod
    def _term_output(term: ObservationTermEntry, window: torch.Tensor) -> torch.Tensor:
        return window.flatten(1) if term.flatten_history_dim or term.history_length == 0 else window

    def commit(self) -> None:
        """Publish exactly one control-step endpoint, repeat-filling new episodes."""
        self._observe_kernel(self.frame_output)
        for name, group in self.groups.items():
            frame_history_length = self._frame_history_lengths[name]
            if frame_history_length is not None:
                values = self.frame_output[name]
                if frame_history_length > 1:
                    window = self._frame_history[name]
                    window.copy_(append_observation(window, values, self._history_reset))
                else:
                    window = values.unsqueeze(1)
                self.observation[name].copy_(window)
                continue
            parts = []
            offset = 0
            for term in group.terms:
                values = self.frame_output[name][:, offset : offset + term.size]
                offset += term.size
                if term.history_length > 1:
                    window = self._history[name, term.name]
                    window.copy_(append_observation(window, values, self._history_reset))
                else:
                    window = values.unsqueeze(1)
                parts.append(self._term_output(term, window))
            self.observation[name].copy_(torch.cat(parts, dim=-1))
        self._history_reset.fill_(False)

    def preview(self, env_ids: torch.Tensor) -> FinalObs:
        """Append the current endpoint to owned windows without committing history."""
        self._observe_kernel(self._scratch)
        stacked = {}
        for name, group in self.groups.items():
            frame_history_length = self._frame_history_lengths[name]
            if frame_history_length is not None:
                values = self._scratch[name][env_ids]
                stacked[name] = (
                    append_observation(self._frame_history[name][env_ids], values)
                    if frame_history_length > 1
                    else values.unsqueeze(1)
                )
                continue
            parts = []
            offset = 0
            for term in group.terms:
                values = self._scratch[name][env_ids, offset : offset + term.size]
                offset += term.size
                window = (
                    append_observation(self._history[name, term.name][env_ids], values)
                    if term.history_length > 1
                    else values.unsqueeze(1)
                )
                parts.append(self._term_output(term, window))
            stacked[name] = torch.cat(parts, dim=-1)
        return FinalObs(env_ids.clone(), EnvObs(stacked))
