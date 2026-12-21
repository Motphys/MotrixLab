# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import abc
import dataclasses
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Generic, TypeVar

import gymnasium as gym
import torch

from motrix_env_core.base import ABEnv, EnvCfg
from motrix_env_core.metrics import EpisodeMetricBatch
from motrix_env_core.observations import ObservationSpec
from motrix_env_core.perf import Perf, perf_root
from motrix_env_core.sim.backend import RenderConfig, SimRenderer
from motrix_env_core.sim.device import execution_device_context

EnvCfgType = TypeVar("EnvCfgType", bound=EnvCfg)


@dataclass
class EnvObs:
    """Named observations in the public torch state contract; policy is required."""

    groups: dict[str, torch.Tensor]

    def __post_init__(self) -> None:
        if "policy" not in self.groups:
            raise ValueError("EnvObs requires a 'policy' observation group.")

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.groups[name]

    @property
    def policy(self) -> torch.Tensor:
        return self.groups["policy"]

    @property
    def value(self) -> torch.Tensor | None:
        return self.groups.get("value")

    @property
    def value_or_policy(self) -> torch.Tensor:
        return self.policy if self.value is None else self.value


@dataclass
class FinalObs:
    """Owned pre-reset observations of the current transition's truncated rows.

    Rows in ``obs`` align with ``env_ids``. Tensors remain valid across steps;
    consumers must treat them as read-only. ``obs.value`` stays optional.
    """

    env_ids: torch.Tensor
    obs: EnvObs


@dataclass(frozen=True)
class ArrayEnvState:
    """Public transition state; all lifecycle values are torch tensors.

    Frozen on purpose: the state is a projection over frontend-owned buffers.
    Supported updates are in-place tensor writes through the views, owner
    rebinding on the concrete frontend, and :meth:`replace` for derived
    snapshots; field rebinding on a projected state would be silently lost,
    so it raises instead.
    """

    obs: EnvObs
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    episode_steps: torch.Tensor
    # Per-term reward breakdown for the latest transition, purely for
    # logging and diagnostics (console panel, TensorBoard). The framework
    # never derives ``reward`` by suming these entries: the manager frontend
    # sums its weighted terms into the total itself, direct tasks report the
    # total independently, and the entries need not sum to it. Freshly
    # written every transition; empty when the environment does not
    # decompose reward.
    reward_terms: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)
    # Live diagnostics view. Per-environment quantities stay unreduced as
    # ``(num_envs,)`` tensors; batch-level gauges are scalars. Values reflect
    # the latest step and are reduced by :meth:`process_metrics`.
    metrics: dict[str, float | torch.Tensor] = dataclasses.field(default_factory=dict)
    # None when no row truncated or the implementation does not capture finals.
    final_obs: FinalObs | None = None
    # Raw completed-episode statistics for this boundary, keyed by configured
    # metric name. Borrowed until the next step/reset; consumers own
    # copying and accumulation across steps, independently of logging cadence.
    episode_metrics: Mapping[str, EpisodeMetricBatch] = dataclasses.field(default_factory=dict)

    @property
    def done(self) -> torch.Tensor:
        return self.terminated | self.truncated

    def replace(self, **updates) -> "ArrayEnvState":
        return dataclasses.replace(self, **updates)

    def process_metrics(self) -> dict[str, float]:
        """Reduce per-environment metrics into batch-level scalar floats.

        Per-environment tensors are reduced with their mean (bool tensors
        become trigger rates); scalars pass through. The result is a fresh,
        small dict that is safe to retain across steps.
        """
        result: dict[str, float] = {}
        pending: dict[tuple[torch.device, torch.dtype], dict[str, torch.Tensor]] = {}
        for name, value in self.metrics.items():
            if isinstance(value, torch.Tensor):
                if value.ndim:
                    value = value.float().mean()
                if value.is_cuda:
                    pending.setdefault((value.device, value.dtype), {})[name] = value
                    continue
            result[name] = float(value)
        if not pending:
            return result
        for batch in pending.values():
            result.update(zip(batch, map(float, torch.stack(list(batch.values())).tolist()), strict=True))
        return {name: result[name] for name in self.metrics}

    def validate(self) -> None:
        """Validate that the transition state's fields share one batch width.

        Callers guarantee tensor types: task- and framework-produced values
        are torch tensors by the frontend contract.
        """
        num_envs = self.obs.policy.shape[0]
        for observation in self.obs.groups.values():
            assert observation.shape[0] == num_envs, observation.shape
        assert self.reward.shape == (num_envs,), self.reward.shape
        assert self.terminated.shape == (num_envs,), self.terminated.shape
        assert self.truncated.shape == (num_envs,), self.truncated.shape
        assert self.episode_steps.shape == (num_envs,), self.episode_steps.shape


def _as_obs(obs: EnvObs | torch.Tensor) -> EnvObs:
    """Normalize an observation value to :class:`EnvObs`.

    A bare tensor is adopted as the policy observation; ``EnvObs`` values
    pass through unchanged.
    """
    if isinstance(obs, EnvObs):
        return obs
    return EnvObs({"policy": obs})


class ArrayEnv(ABEnv, Generic[EnvCfgType]):
    """Simulator-agnostic environment lifecycle with a torch-only public state.

    ``ArrayEnv`` owns the step / auto-reset / truncation lifecycle shared by
    torch-frontend environments. It is deliberately free of simulator-state
    concepts: subclasses address simulator rows themselves inside the reset
    hooks, so the frontend only ever speaks in environment indices.

    The public ``state`` is an abstract projection owned by each frontend:
    it owns nothing itself, and every tensor it exposes belongs to an owning
    component — the episode-lifecycle tensors below, the frontend's
    reward/termination storage, and the frontend's published observation.
    """

    _cfg: EnvCfgType
    _render_spacing: float

    def __init__(self, cfg: EnvCfgType, num_envs: int = 1):
        self._cfg = cfg
        self._num_envs = num_envs
        self.perf = Perf()
        self.engine_error_codes = torch.zeros(num_envs, dtype=torch.int32)
        self.engine_error_mask = torch.zeros(num_envs, dtype=torch.bool)
        self._truncated = torch.zeros(num_envs, dtype=torch.bool)
        self._episode_steps = torch.zeros(num_envs, dtype=torch.long)
        self._common_steps = self._episode_steps.new_zeros(())
        self._initialized = False
        self._final_obs: FinalObs | None = None
        self._metrics: dict[str, float | torch.Tensor] = {}
        if cfg.scene is None:
            raise ValueError("EnvCfg.scene must be configured")
        self._render_spacing = cfg.render_spacing

    @property
    @abc.abstractmethod
    def state(self) -> ArrayEnvState:
        """Current public transition state, projected by the concrete frontend."""

    @property
    def is_initialized(self) -> bool:
        """Whether the live state exists and the environment can step."""
        return self._initialized

    @property
    def cfg(self) -> EnvCfgType:
        """Get the environment configuration."""
        return self._cfg

    @property
    def render_spacing(self) -> float:
        """Get the render spacing for multi-environment layouts."""
        return self._render_spacing

    @property
    def device(self) -> torch.device:
        return self._episode_steps.device

    @property
    def common_steps(self) -> torch.Tensor:
        """Completed control steps since construction, as a borrowed read-only int64 scalar.

        Advances once after transition evaluation, regardless of batch size or
        physics substeps. Resets and repeated initialization preserve the count.
        """
        return self._common_steps

    def device_context(self) -> AbstractContextManager[object]:
        """Run initialization, rollout, reset and renderer cleanup on the simulation device."""
        return execution_device_context(self.device)

    @property
    def num_envs(self) -> int:
        """Get the number of parallel environment rows."""
        return self._num_envs

    def reset(self, env_ids: torch.Tensor | None = None) -> ArrayEnvState:
        """Restart episodes and return the full live state inside ``env.device_context()``.

        Call without IDs for the first reset or a fresh batch. A full reset
        starts a new metrics boundary and reports any nonempty prior episodes.
        After initialization, passing a 1-D integer tensor of row IDs restarts just those episodes,
        publishing their first observations without advancing other rows.
        Selected resets clear final_obs, retain reward and done flags, and accumulate
        episode metrics at the current boundary. Neither form advances time.
        """
        if env_ids is not None:
            env_ids = self._reset_ids(env_ids)
            self._execute_reset(env_ids)
            return self._finish_selected_reset(env_ids)

        self._begin_step_metrics()
        self.engine_error_codes.zero_()
        self.engine_error_mask.zero_()
        self._final_obs = None
        self._truncated.zero_()
        self._init_owned_state()
        self._execute_reset(torch.arange(self._num_envs, device=self.device))
        self._finalize_initial_state()
        state = self.state
        with self.perf.scope("observation"):
            self.compute_observation(state)
        state.validate()
        self._initialized = True
        return state

    def _init_owned_state(self) -> None:
        """Initialize frontend-owned runtime state before the first reset.

        Frontends seed their owned reward/termination outputs and any
        additional owned state (compiled programs, kernel buffers) here;
        the reset pass over all lanes runs afterwards.
        """

    def _finalize_initial_state(self) -> None:
        """Finish frontend storage after reset, before projecting or publishing state.

        Frontends may infer observation layouts from the reset inputs here.
        This hook runs during explicit initialization, never during a step.
        """

    def _zeros_box(self, space: gym.spaces.Box) -> torch.Tensor:
        dtype = torch.from_numpy(space.low).dtype
        return torch.zeros((self._num_envs, *space.shape), dtype=dtype)

    def _zeros_obs(self, spec: ObservationSpec) -> EnvObs:
        return EnvObs({name: self._zeros_box(group.space) for name, group in spec.groups.items()})

    def _assign_obs(self, dst: EnvObs, mask: torch.Tensor, src: EnvObs | torch.Tensor) -> None:
        src = _as_obs(src)
        for name, destination in dst.groups.items():
            destination[mask] = src[name]

    def _reset_done_envs(self, *, capture_final_obs: bool = False) -> None:
        """Reset all environment rows marked terminated or truncated."""
        with self.perf.scope("done_mask"):
            done = self.state.terminated | self._truncated
            env_ids = torch.nonzero(done, as_tuple=True)[0]
        if not env_ids.numel():
            return

        self._prepare_episode_reset(env_ids, capture_final_obs)
        with self.perf.scope("reset_envs"):
            self._execute_reset(env_ids)

    def _prepare_episode_reset(self, env_ids: torch.Tensor, capture_final_obs: bool) -> None:
        """Snapshot truncated rows before resetting any episode state."""
        if capture_final_obs and type(self)._capture_final_obs is not ArrayEnv._capture_final_obs:
            trunc_ids = torch.nonzero(self._truncated, as_tuple=False).flatten()
            if trunc_ids.numel():
                with self.perf.scope("final_obs"):
                    self._final_obs = self._capture_final_obs(trunc_ids)
        # A CPU check avoids touching all reward columns on ordinary resets.
        # On GPU, apply the mask directly rather than synchronizing with the host.
        if not self.engine_error_mask.is_cpu or self.engine_error_mask.any():
            self._clear_failed_rewards()

    @abc.abstractmethod
    def _clear_failed_rewards(self) -> None:
        """Zero total and per-term rewards for rows selected by ``engine_error_mask``."""

    @abc.abstractmethod
    def _execute_reset(self, env_ids: torch.Tensor) -> None:
        """Reset rows and clear episode counters after callbacks, without publishing observations."""

    def _reset_ids(self, env_ids: torch.Tensor, label: str = "env_ids") -> torch.Tensor:
        if not self.is_initialized:
            raise RuntimeError("Call reset() without row IDs before resetting selected environments.")

        if not isinstance(env_ids, torch.Tensor):
            raise TypeError(f"Pass {label} as torch.tensor([...], dtype=torch.long).")
        if env_ids.ndim != 1 or env_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError(f"{label} must be a one-dimensional tensor with an integer dtype.")
        return env_ids.to(device=self.device, dtype=torch.long)

    def _finish_selected_reset(self, env_ids: torch.Tensor) -> ArrayEnvState:
        self._final_obs = None
        if env_ids.numel():
            with self.perf.scope("observation"):
                self._publish_reset_observation(env_ids)
        return self.state

    def _publish_reset_observation(self, env_ids: torch.Tensor) -> None:
        """Publish only reset rows. Stateful observations must also restrict history writes to these rows."""
        state = self.state
        scratch = EnvObs({name: value.clone() for name, value in state.obs.groups.items()})
        self.compute_observation(state.replace(obs=scratch))
        for name, output in state.obs.groups.items():
            output[env_ids] = scratch[name][env_ids]

    def _capture_final_obs(self, env_ids: torch.Tensor) -> FinalObs | None:
        """Capture truncated rows before reset; default implementation is unsupported.

        Called after transition and truncation updates, before any reset write.
        Implementations must leave normal observations and task state unchanged
        and return owned row tensors, without advancing observation history.
        """
        return None

    def _begin_step_metrics(self) -> None:
        """Clear previous boundary's episode outputs before step/full reset.

        The default has no episode outputs. Frontends that publish them clear
        only their ended buffers here, never the ongoing episode reductions.
        Selected resets stage into the current boundary instead; callers read
        ``state.episode_metrics`` after their last reset and record it once.
        """

    @property
    def has_truncation(self) -> bool:
        """Override if the frontend can truncate, so collectors can reserve final observation storage."""
        return False

    def _update_truncate(self) -> None:
        """Optional frontend hook after engine errors and step counting, before auto-reset."""

    @abc.abstractmethod
    def create_renderer(self, config: RenderConfig) -> SimRenderer:
        """Create the backend-owned renderer bound to this environment."""

    @abc.abstractmethod
    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        """Apply the action to the environment.

        Args:
            actions (torch.Tensor): The actions to apply
            state (ArrayEnvState): The environment state to apply the actions.
        """

    @abc.abstractmethod
    def compute_transition(self, state: ArrayEnvState) -> None:
        """Update the environment state after physics step

        This is the only full simulator-data refresh point of a step: concrete
        environments execute their whole read program here before deriving
        reward, termination, and metrics. It must not write ``state.obs`` —
        observations belong to :meth:`compute_observation`.

        Args:
            state (ArrayEnvState): The environment state to update
        """

    @abc.abstractmethod
    def physics_step(self) -> None:
        """Advance physics and overwrite ``engine_error_codes`` for every row.

        Zero means success; nonzero backend codes trigger termination and reset.
        Codes and ``engine_error_mask`` remain available after reset until the
        next step. Exceptions unrelated to row-level numerical errors propagate.
        """

    def _prev_physics_step(self) -> None:
        """Clear per-step transition outputs before advancing physics."""
        self._final_obs = None
        state = self.state
        state.reward[:] = 0.0
        state.terminated[:] = False
        state.truncated[:] = False

    def _pre_compute_observation(self) -> None:
        """Prepare the step endpoint's observation write target after auto-reset.

        Called only by ``step()``, immediately before obtaining the state
        projection passed to ``compute_observation``. Frontends may select an
        alternate buffer here without overwriting the published starting obs.
        Initialization and explicit observation calls do not invoke this hook.
        """

    def compute_observation(self, state: ArrayEnvState) -> None:
        """Publish whole-batch observations from already-refreshed inputs.

        Called after initialization and each control step. No additional
        simulator reads belong in this method. The default preserves
        observations already present in ``state``.
        """
        return None

    @perf_root("step")
    def step(self, actions: torch.Tensor, *, capture_final_obs: bool = True) -> ArrayEnvState:
        """Advance one control step.

        Timing: ``apply_action`` -> ``physics_step`` -> ``compute_transition``
        (the only full simulator-data refresh) -> episode bookkeeping ->
        optional pre-reset ``final_obs`` capture for truncated rows ->
        ``_execute_reset(env_ids)`` for done rows (may refresh selected rows) ->
        ``_pre_compute_observation`` (select endpoint buffers) ->
        ``compute_observation`` (whole-batch endpoint publication).

        Buffer lifetime (DirectEnv and ManagerEnv):
            The returned state is a frozen projection, not an owned snapshot.
            Its tensors and diagnostic dictionaries belong to the environment;
            callers must treat them as read-only. Freezing the state prevents
            field rebinding, not mutation of the underlying buffers.

            ``state.obs`` uses alternating buffers. Observations returned by
            this call remain valid through the next ``step()`` and its return,
            allowing collectors to record both endpoints afterwards. The step
            after that may overwrite them. This guarantee covers ordinary
            stepping only: explicit initialization, reset, or observation
            publication may invalidate borrowed observations earlier.

            ``reward``, ``terminated``, ``truncated``, ``episode_steps``,
            ``reward_terms``, ``metrics``, and ``episode_metrics`` are live views, not double-buffered
            snapshots. Consume or copy them before the next step or another
            mutating environment call; retaining the state object does not
            retain their values. Same-device ``Tensor.to()`` need not copy.

            Callers that do not consume timeout bootstrap observations may pass
            ``capture_final_obs=False``. For this call, ``final_obs`` is None
            even on truncation and the capture hook is not called. This skips
            preview RNG draws; identical seeds and capture-request sequences are
            reproducible, not necessarily different request sequences.
            Truncation flags, auto-reset and normal observation publication
            (including shapes and history) retain their usual semantics.

            ``final_obs``, when present, is an owned pre-reset snapshot and
            remains valid across later steps even though the environment's
            current ``final_obs`` is replaced or cleared. Clone any other
            tensors (and copy dictionary contents) that must outlive the
            borrowed-buffer lifetime; finish asynchronous copies before reuse.
        """
        if not self.is_initialized:
            with self.perf.scope("initialize"):
                self.reset()

        self._begin_step_metrics()
        self._prev_physics_step()
        # Cache the projection for the transition phases: its tensor fields
        # are views over the owner tensors, so in-place writes pass through.
        state = self.state
        with self.perf.scope("apply_action"):
            self.apply_action(actions, state)
        with self.perf.scope("physics"):
            self.physics_step()
            self.engine_error_mask.copy_(self.engine_error_codes != 0)
        # TODO: Failed physics rows still participate in the batch transition.
        # Consider excluding them if needed, without a separate reset path.
        with self.perf.scope("transition"):
            self.compute_transition(state)
        state.terminated.logical_or_(self.engine_error_mask)
        self._episode_steps.add_(1)
        self._common_steps.add_(1)
        self._update_truncate()
        with self.perf.scope("reset"):
            self._reset_done_envs(capture_final_obs=capture_final_obs)
        with self.perf.scope("observation"):
            self._pre_compute_observation()
            # The hook may have selected another observation buffer; do not
            # pass the cached starting projection as the endpoint write target.
            self.compute_observation(self.state)
        # Publish a fresh projection: step bookkeeping above rebound owner
        # fields (the final-observation snapshot, the reward-term breakdown)
        # that the cached view still holds stale.
        return self.state


__all__ = ["ArrayEnv", "ArrayEnvState", "EnvCfgType", "EnvObs", "FinalObs"]
