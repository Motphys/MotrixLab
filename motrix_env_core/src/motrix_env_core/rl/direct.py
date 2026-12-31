# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Backend-neutral direct-workflow frontend environment.

``DirectRLEnv`` consumes the SimBackend boundary (see
``wiki/design/direct-env-sim-backend.md``): the backend is exposed as
``self.sim`` and concrete environments compile their own model/read programs
and write programs against it. No concrete simulator type crosses this module.
"""

from __future__ import annotations

import abc
from typing import TypeVar, final

import torch

from motrix_env_core.base import EnvCfg, RegisteredEnv
from motrix_env_core.config import configclass
from motrix_env_core.config.scene.base import BodyCfg
from motrix_env_core.observations import EnvObs
from motrix_env_core.rl.env import ArrayEnvState, ArrayRLEnv, EpisodeCfg
from motrix_env_core.sim.backend import (
    RecordConfig,
    RenderConfig,
    SimBackend,
    SimRenderer,
)


@configclass
class DirectRLEnvCfg(EnvCfg, EpisodeCfg):
    """Base configuration for direct-workflow environments."""

    # Seed for tasks that own a reset random-number generator. None requests a random seed.
    seed: int | None = None


DirectRLEnvCfgType = TypeVar("DirectRLEnvCfgType", bound=DirectRLEnvCfg)


class DirectRLEnv(ArrayRLEnv[DirectRLEnvCfgType], RegisteredEnv):
    """Direct-workflow frontend that exposes only the simulator backend.

    Concrete environments own their model/data query declarations and compile
    those programs in their own constructors.

    Initialize sensor samples and history for selected rows in ``_reset_idx``.
    Advance them once per control step in ``compute_transition``, before
    automatic resets. Neither hook writes ``state.obs``.
    ``compute_observation`` may run again for the same control time, including
    when only another row resets. Fill the supplied observation groups from
    cached inputs without drawing randomness or mutating any other state.
    """

    @classmethod
    def from_config(
        cls,
        cfg: EnvCfg,
        num_envs: int,
        backend: str | None,
        seed: int | None,
        *,
        headless: bool = False,
        record: RecordConfig | None = None,
    ) -> RegisteredEnv:
        output = {"headless": headless, "record": record} if headless or record is not None else {}
        if not isinstance(cfg, DirectRLEnvCfg):
            raise TypeError("DirectRLEnv requires DirectRLEnvCfg")
        if seed is not None:
            cfg.seed = seed
        return cls(cfg, num_envs=num_envs, backend=backend, **output)

    def __init__(
        self,
        cfg: DirectRLEnvCfgType,
        num_envs: int = 1,
        backend: str | None = None,
        *,
        headless: bool = False,
        record: RecordConfig | None = None,
    ):
        super().__init__(cfg, num_envs)
        from motrix_env_core.sim.registry import resolve_env_backend

        for entity_name, obj in cfg.scene.iter_objs():
            if isinstance(obj, BodyCfg) and obj.actuators is not None:
                for actuator_name, actuator in obj.actuators.items():
                    if actuator.delay_max_lag > 0:
                        raise ValueError(
                            f"Actuator delay for {entity_name!r}/{actuator_name!r} requires "
                            "ManagerBasedEnv or ManagerBasedRLEnv."
                        )

        factory = resolve_env_backend(backend if backend is not None else cfg.backend)
        # Construction compiles the scene inside the backend: no compiled
        # artifact crosses the boundary.
        render = RenderConfig(headless=headless, record=record)
        self.sim: SimBackend = factory(cfg.scene, cfg.sim, num_envs, render=render)
        self._reward = torch.zeros(num_envs)
        self._terminated = torch.zeros(num_envs, dtype=torch.bool)
        self._obs: EnvObs | None = None
        self._reward_terms: dict[str, torch.Tensor] = {}

    @property
    def has_truncation(self) -> bool:
        """Whether the configured step limit can truncate episodes.

        Override when truncation is not governed by the default step limit.
        Use the step result, not this capability, for individual transitions.
        """
        return bool(self._max_episode_steps())

    def _max_episode_steps(self) -> int | None:
        return self._cfg.max_episode_steps

    def _update_truncate(self) -> None:
        """Mark rows that reached the configured episode limit."""
        max_episode_steps = self._max_episode_steps()
        if max_episode_steps:
            self._truncated[:] = self._episode_steps >= max_episode_steps

    @final
    def _execute_reset(self, env_ids: torch.Tensor) -> None:
        self._reset_idx(env_ids)
        self._episode_steps.index_fill_(0, env_ids, 0)

    @abc.abstractmethod
    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        """Reset simulator and task state while the previous episode lengths are still readable."""

    def _init_owned_state(self) -> None:
        spec = self.observation_spec
        if "policy" not in spec.groups:
            raise ValueError("DirectRLEnv requires a 'policy' observation group.")
        self._obs_buffers = (self._zeros_obs(spec), self._zeros_obs(spec))
        self._obs_index = 0
        self._obs = self._obs_buffers[self._obs_index]
        self._reward.zero_()
        self._terminated.zero_()
        self._metrics.clear()
        self._reward_terms.clear()

    def _prev_physics_step(self) -> None:
        super()._prev_physics_step()
        # Metrics and reward terms are per-step outputs like reward and
        # termination: start every step from empty owner dicts so partial
        # task writes never leak the previous step's values. Tasks write
        # both through the projected state (``state.metrics.update(...)``,
        # ``state.reward_terms.update(...)``) without a manual clear. (The
        # manager frontend instead projects fixed-key views over term-owned
        # buffers that terms overwrite in place, so it clears nothing here.)
        self._metrics.clear()
        self._reward_terms.clear()

    def _clear_failed_rewards(self) -> None:
        self._reward.masked_fill_(self.engine_error_mask, 0.0)
        # Tasks may publish borrowed views. Replace entries without modifying their sources.
        for name, value in self._reward_terms.items():
            mask = self.engine_error_mask.view(-1, *([1] * (value.ndim - 1)))
            self._reward_terms[name] = value.masked_fill(mask, 0.0)

    def _pre_compute_observation(self) -> None:
        # Retain the starting observation through step return for collectors,
        # including same-device CPU views that do not copy the tensor.
        self._obs_index = 1 - self._obs_index
        self._obs = self._obs_buffers[self._obs_index]

    @property
    def state(self) -> ArrayEnvState:
        """Project the public state over the direct frontend's owned tensors."""
        return ArrayEnvState(
            obs=self._obs,
            reward=self._reward,
            terminated=self._terminated,
            truncated=self._truncated,
            episode_steps=self._episode_steps,
            reward_terms=self._reward_terms,
            metrics=self._metrics,
        )

    @property
    def num_dof_pos(self) -> int:
        return self.sim.num_dof_pos

    @property
    def num_dof_vel(self) -> int:
        return self.sim.num_dof_vel

    @property
    def num_actuators(self) -> int:
        return self.sim.num_actuators

    def create_renderer(self, config: RenderConfig) -> SimRenderer:
        return self.sim.create_renderer(
            config,
            num_envs=self.num_envs,
            render_spacing=self.render_spacing,
        )

    def physics_step(self) -> None:
        self.sim.step(self._cfg.sim_substeps, result=self.engine_error_codes)


__all__ = ["DirectRLEnv", "DirectRLEnvCfg"]
