# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import math
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from motrix_env_core.array.env import EnvObs
from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.functional import bind_functional_params
from motrix_env_core.manager.terms import BaseTerm, canonicalize_term_args, canonicalize_term_kwargs
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec, append_observation, repeat_observation

if TYPE_CHECKING:
    from motrix_env_core.manager.env import ManagerBasedEnvCfg
    from motrix_env_core.manager.resolver import ObservationTermCall


@configclass(kw_only=True)
class UniformNoiseCfg:
    """Symmetric additive uniform noise, measured before clipping and scaling."""

    amplitude: float = 0.0


@dataclass(frozen=True)
class ObservationPostprocessing:
    """Build-time constants consumed inside the fused observation group."""

    noise_amplitude: float = 0.0
    clip: tuple[float, float] | None = None
    scale: float = 1.0

    def apply(self, ctx: ManagerContext, out: torch.Tensor) -> None:
        if self.noise_amplitude != 0.0:
            out.add_((ctx.rand.uniform_like(out) * 2.0 - 1.0) * self.noise_amplitude)
        if self.clip is not None:
            out.clamp_(self.clip[0], self.clip[1])
        if self.scale != 1.0:
            out.mul_(self.scale)


@configclass(kw_only=True)
class ObservationTermCfg(abc.ABC):
    """Configuration that creates one environment-local observation term."""

    history_length: int = 0
    flatten_history_dim: bool = True
    noise: UniformNoiseCfg | None = None
    clip: tuple[float, float] | None = None
    scale: float = 1.0

    @abc.abstractmethod
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        """Assemble the runtime term (dispatch plus static arguments)."""


@dataclass(frozen=True)
class ObservationRuntime(abc.ABC):
    """Own sensor state; the manager owns the sampled result and observation history."""

    @abc.abstractmethod
    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        """Clear private episode state without sampling the first frame."""

    @abc.abstractmethod
    def compute(self, ctx: ManagerContext, env_ids: torch.Tensor | None, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Sample once. None samples the full batch (N,D), including auto-reset rows.
        Only explicit selected resets pass IDs for compact output (K,D). Use private state set
        by reset, not the presence of IDs, to identify the first sample.

        Declared inputs remain full-batch. A returned tensor may alias owned state.
        """


@dataclass(slots=True, init=False)
class ObsTerm(BaseTerm[Callable[..., torch.Tensor] | ObservationRuntime]):
    """Bind a pure observation function or the inputs of a stateful observation."""

    def __post_init__(self) -> None:
        if not isinstance(self.dispatch, ObservationRuntime):
            BaseTerm.__post_init__(self)


@configclass(kw_only=True)
class FuncObservationCfg(ObservationTermCfg):
    """Return a fixed-width batched signal from ``func(ctx, **params)``."""

    func: Callable[..., torch.Tensor]
    params: dict[str, Any] = field(default_factory=dict)

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(self.func, kwargs=bind_functional_params(self.func, self.params))


@configclass
class ManagerObservationGroupCfg:
    """Observation terms and group-level processing options.

    Declare terms in the ordered ``terms`` dictionary, separately from
    group-level processing options. A ``None`` value disables a term.
    """

    terms: dict[str, ObservationTermCfg | None] = field(default_factory=dict)
    history_length: int | None = None
    flatten_history_dim: bool = True
    enable_corruption: bool = False

    def to_dict(self) -> dict[str, ObservationTermCfg]:
        """Return observation term configs keyed by their declaration names."""
        return manager_group_to_dict(self.terms, None, ObservationTermCfg, label="observation term")


@configclass
class ManagerObservationsCfg:
    """Typed declaration groups for one environment's observation terms."""

    def to_dict(self) -> dict[str, ManagerObservationGroupCfg]:
        """Return observation groups keyed by their declaration names."""
        return manager_group_to_dict(
            self, ManagerObservationsCfg, ManagerObservationGroupCfg, label="observation group"
        )


@dataclass(frozen=True)
class ObservationTermEntry:
    name: str
    call: ObservationTermCall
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
    def observation_spec(self) -> ObservationGroupSpec:
        shape = self.output_shape
        if len(shape) == 2:
            return ObservationGroupSpec(
                gym.spaces.Box(-np.inf, np.inf, (self.size,), dtype=np.float32),
                shape[0],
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


def _finite_scalar(value: float, context: str) -> float:
    if not isinstance(value, numbers.Real) or isinstance(value, (bool, np.bool_)) or not math.isfinite(value):
        raise ValueError(f"{context} must be a finite real scalar.")
    return float(value)


def _create_postprocessing(cfg: ObservationTermCfg, enable_corruption: bool, context: str) -> ObservationPostprocessing:
    amplitude = 0.0
    if cfg.noise is not None:
        if not isinstance(cfg.noise, UniformNoiseCfg):
            raise TypeError(f"{context} noise must be UniformNoiseCfg or None.")
        amplitude = _finite_scalar(cfg.noise.amplitude, f"{context} noise.amplitude")
        if amplitude < 0.0:
            raise ValueError(f"{context} noise.amplitude must be non-negative.")
    clip = None
    if cfg.clip is not None:
        if not isinstance(cfg.clip, (tuple, list)) or len(cfg.clip) != 2:
            raise ValueError(f"{context} clip must be a (min, max) tuple.")
        clip = tuple(_finite_scalar(value, f"{context} clip") for value in cfg.clip)
        if clip[0] > clip[1]:
            raise ValueError(f"{context} clip minimum must not exceed maximum.")
    scale = _finite_scalar(cfg.scale, f"{context} scale")
    return ObservationPostprocessing(amplitude if enable_corruption else 0.0, clip, scale)


def assemble_observation_terms(
    cfg: ManagerBasedEnvCfg,
    ctx: BuildContext,
) -> dict[str, dict[str, ObsTerm]]:
    """Assemble dispatches before simulator queries and output widths are resolved."""
    groups = {}
    owners: dict[int, str] = {}
    for group_name, term_cfgs in cfg.observation_cfgs().items():
        terms = {}
        for term_name, term_cfg in term_cfgs.items():
            context = f"Observation term {group_name}.{term_name}"
            try:
                created = term_cfg(ctx)
                if not isinstance(created, ObsTerm):
                    raise TypeError(f"__call__() must return ObsTerm, got {type(created).__name__}.")
                if isinstance(created.dispatch, ObservationRuntime):
                    identity = id(created.dispatch)
                    if identity in owners:
                        raise ValueError(f"Runtime already bound to {owners[identity]}; create a fresh instance.")
                    owners[identity] = context
                terms[term_name] = ObsTerm(
                    created.dispatch,
                    *canonicalize_term_args(created.args, context=context),
                    kwargs=canonicalize_term_kwargs(created.kwargs, context=context),
                )
            except (TypeError, ValueError) as error:
                raise type(error)(f"{context}: {error}") from error
        groups[group_name] = terms
    return groups


def create_observation_groups(
    cfg: ManagerBasedEnvCfg,
    ctx: ManagerContext,
    calls: dict[str, dict[str, ObservationTermCall]],
    *,
    sim_states: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, ObservationGroupEntry]:
    """Infer layouts for functional observations without consuming a real frame."""
    groups, _ = _assemble_groups(cfg, ctx, calls, sim_states=sim_states, sample_initial=False)
    return groups


def sample_initial_observations(
    cfg: ManagerBasedEnvCfg,
    ctx: ManagerContext,
    calls: dict[str, dict[str, ObservationTermCall]],
    *,
    sim_states: Mapping[str, torch.Tensor],
) -> tuple[dict[str, ObservationGroupEntry], EnvObs]:
    """Return the resolved layouts and the first postprocessed frame for publication."""
    groups, frames = _assemble_groups(cfg, ctx, calls, sim_states=sim_states, sample_initial=True)
    return groups, EnvObs(frames)


def _assemble_groups(
    cfg: ManagerBasedEnvCfg,
    ctx: ManagerContext,
    calls: dict[str, dict[str, ObservationTermCall]],
    *,
    sim_states: Mapping[str, torch.Tensor] | None,
    sample_initial: bool,
) -> tuple[dict[str, ObservationGroupEntry], dict[str, torch.Tensor]]:
    from motrix_env_core.manager.resolver import infer_observation_size, observation_width

    groups: dict[str, ObservationGroupEntry] = {}
    initial_frames: dict[str, torch.Tensor] = {}
    for group_name, term_cfgs in cfg.observation_cfgs().items():
        entries = []
        frames = []
        group_size = 0
        group_cfg = cfg.observation_group_cfgs()[group_name]
        group_history = group_cfg.history_length if isinstance(group_cfg, ManagerObservationGroupCfg) else None
        enable_corruption = group_cfg.enable_corruption if isinstance(group_cfg, ManagerObservationGroupCfg) else False
        if not isinstance(enable_corruption, bool):
            raise TypeError(f"Observation group {group_name!r} enable_corruption must be a bool.")
        if group_history is not None:
            _validate_history_length(group_history, f"Observation group {group_name!r}")
        for term_name, term_cfg in term_cfgs.items():
            call = calls[group_name][term_name]
            history_length = term_cfg.history_length if group_history is None else group_history
            flatten_history_dim = (
                group_cfg.flatten_history_dim
                if isinstance(group_cfg, ManagerObservationGroupCfg) and group_history is not None
                else term_cfg.flatten_history_dim
            )
            if group_history is None:
                _validate_history_length(history_length, f"Observation term {group_name}.{term_name}")
            postprocessing = _create_postprocessing(
                term_cfg, enable_corruption, f"Observation term {group_name}.{term_name}"
            )
            if not sample_initial:
                resolved_size = infer_observation_size(call, ctx, sim_states=sim_states)
            else:
                # A stateful sample cannot be replayed after a shape-only probe.
                with torch.no_grad():
                    value = call.sample(ctx, None, sim_states=sim_states)
                    resolved_size = observation_width(call, value, ctx.env_id.numel())
                    frame = value.to(dtype=torch.float32, copy=True)
                    postprocessing.apply(ctx, frame)
                    frames.append(frame)
            entries.append(
                ObservationTermEntry(
                    term_name,
                    replace(call, postprocessing=postprocessing),
                    resolved_size,
                    history_length,
                    flatten_history_dim,
                )
            )
            group_size += resolved_size
        if entries:
            prefix = entries[0].output_shape[:-1]
            if any(entry.output_shape[:-1] != prefix for entry in entries):
                raise ValueError(
                    f"Observation group {group_name!r} term outputs cannot concatenate along the last dimension: "
                    f"{[(entry.name, entry.output_shape) for entry in entries]}. "
                    "Use flattened histories or matching non-flattened history lengths."
                )
            if sample_initial:
                initial_frames[group_name] = torch.cat(frames, dim=1)
            groups[group_name] = ObservationGroupEntry(group_name, tuple(entries), group_size)
    if "policy" not in groups:
        raise ValueError("Manager environment config requires a 'policy' observation group.")
    return groups, initial_frames


__all__ = [
    "FuncObservationCfg",
    "UniformNoiseCfg",
    "ObservationManager",
    "ManagerObservationGroupCfg",
    "ManagerObservationsCfg",
    "ObsTerm",
    "ObservationRuntime",
    "ObservationGroupEntry",
    "ObservationTermCfg",
    "ObservationTermEntry",
    "assemble_observation_terms",
    "create_observation_groups",
    "sample_initial_observations",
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
        self.spec = ObservationSpec({name: group.observation_spec for name, group in groups.items()})
        self._history_reset = torch.ones(num_envs, dtype=torch.bool)
        self._stack_buffer = _SwapObsBuffer((self._zeros(self.spec), self._zeros(self.spec)))
        self._pending = False
        self._history = {
            (name, term.name): torch.zeros((num_envs, term.history_length, term.size), dtype=torch.float32)
            for name, group in groups.items()
            for term in group.terms
            if term.history_length > 1
        }
        self._group_publishers = {name: self._make_group_publisher(name) for name in groups}

    def bind_observe_kernel(
        self,
        reset_kernel: Callable[[torch.Tensor], EnvObs],
        *,
        publish_kernel: Callable[[EnvObs, torch.Tensor], None],
    ) -> None:
        """Bind selected reset and fused full-batch publication kernels.

        Publication updates every group before clearing the shared reset mask.
        """
        self._reset_kernel = reset_kernel
        self._publish_kernel = publish_kernel

    def seed(self, frames: EnvObs) -> None:
        """Reuse the first samples with the all-rows reset mask, without resampling."""
        for name, group in self.groups.items():
            parts = frames[name].split(tuple(term.size for term in group.terms), dim=1)
            self._group_publishers[name](parts, self.observation[name], self._history_reset)
        self._history_reset.fill_(False)

    def group_publisher(self, name: str) -> Callable[[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor], None]:
        """Return the static tensor-only publication body for this group."""
        return self._group_publishers[name]

    def _make_group_publisher(
        self, name: str
    ) -> Callable[[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor], None]:
        """Build a tensor-only publication body for fusion with raw term evaluation.

        Captured histories are owned, persistent tensors; borrowed output slots
        and the shared reset mask are explicit inputs, never captured slot views.
        """
        entries = tuple((term, self._history.get((name, term.name))) for term in self.groups[name].terms)

        def publish(values: tuple[torch.Tensor, ...], target: torch.Tensor, reset_mask: torch.Tensor) -> None:
            parts = []
            for (term, history), value in zip(entries, values, strict=True):
                if history is not None:
                    window = append_observation(history, value, reset_mask)
                    history.copy_(window)
                else:
                    window = value.unsqueeze(1)
                parts.append(self._term_output(term, window))
            target.copy_(parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1))

        return publish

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

    def begin_step(self) -> EnvObs:
        """Select the next borrowed output without advancing any history."""
        self._stack_buffer.swap()
        self._pending = True
        return self._stack_buffer.current

    def reset(self, env_ids: torch.Tensor) -> None:
        """Invalidate only episode-reset histories, not simulator-only resets."""
        self._history_reset.index_fill_(0, env_ids, True)

    def publish_reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Publish a fresh batch or backfill only explicitly selected lanes."""
        if env_ids is None:
            self._publish_kernel(self.observation, self._history_reset)
            return
        frame = self._reset_kernel(env_ids)
        output = self._stack_buffer.current
        for name, group in self.groups.items():
            parts = []
            offset = 0
            for term in group.terms:
                values = frame[name][:, offset : offset + term.size]
                offset += term.size
                window = repeat_observation(values, max(1, term.history_length))
                if term.history_length > 1:
                    self._history[name, term.name][env_ids] = window
                parts.append(self._term_output(term, window))
            output[name][env_ids] = torch.cat(parts, dim=-1)
        self._history_reset.index_fill_(0, env_ids, False)

    @staticmethod
    def _term_output(term: ObservationTermEntry, window: torch.Tensor) -> torch.Tensor:
        return window.flatten(1) if term.flatten_history_dim or term.history_length == 0 else window

    def commit(self) -> None:
        """Publish exactly one control-step endpoint, repeat-filling new episodes."""
        if self._pending:
            self._publish_kernel(self.observation, self._history_reset)
            self._pending = False
