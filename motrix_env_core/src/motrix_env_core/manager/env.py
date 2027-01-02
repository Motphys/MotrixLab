# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import field
from math import isclose, isfinite
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import torch

from motrix_env_core.base import EnvCfg, RegisteredEnv, normalize_reset_ids
from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.actions import (
    ActionCfg,
    ActionTerm,
    ManagerActionsCfg,
)
from motrix_env_core.manager.commands import CommandCfg, CommandTerm, ManagerCommandsCfg
from motrix_env_core.manager.events import EventCfg, FuncEventCfg, ManagerEventsCfg
from motrix_env_core.manager.functional import bind_functional_params
from motrix_env_core.manager.observations import (
    FuncObservationCfg,
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ObservationGroupEntry,
    ObservationTermCfg,
)
from motrix_env_core.manager.runtime import ManagerRuntime
from motrix_env_core.manager.shared import SharedDataCfg
from motrix_env_core.observations import EnvObs, ObservationSpec
from motrix_env_core.perf import Perf, perf_root
from motrix_env_core.sim.backend import RecordConfig, RenderConfig, SimBackend, SimRenderer
from motrix_env_core.sim.device import execution_device_context

if TYPE_CHECKING:
    from motrix_env_core.manager.resolver import ManagerLayout

logger = logging.getLogger(__name__)


@configclass
class ManagerBasedEnvCfg(EnvCfg):
    """Python environment config with manager groups at the top level.

    Manager declarations may contain functions, queries and model inputs. Their
    conversion or composition through OmegaConf is not a supported contract;
    Hydra-driven training settings belong to the separate RL task configuration.
    """

    commands: dict[str, CommandCfg | None] = field(default_factory=dict)
    events: dict[str, EventCfg | None] = field(default_factory=dict)
    actions: dict[str, ActionCfg | None] = field(default_factory=dict)
    observations: (
        ManagerObservationsCfg | dict[str, ManagerObservationGroupCfg | dict[str, ObservationTermCfg | None] | None]
    ) = field(default_factory=dict)
    shared: dict[str, SharedDataCfg | None] = field(default_factory=dict, kw_only=True)

    def shared_cfgs(self) -> dict[str, SharedDataCfg]:
        return manager_group_to_dict(self.shared, None, SharedDataCfg, label="shared")

    def command_cfgs(self) -> dict[str, CommandCfg]:
        return manager_group_to_dict(self.commands, ManagerCommandsCfg, CommandCfg, label="command")

    def action_cfgs(self) -> dict[str, ActionCfg]:
        return manager_group_to_dict(self.actions, ManagerActionsCfg, ActionCfg, label="action")

    def event_cfgs(self) -> dict[str, EventCfg]:
        return manager_group_to_dict(self.events, ManagerEventsCfg, EventCfg, label="event")

    def observation_group_cfgs(self) -> dict[str, ManagerObservationGroupCfg | dict[str, ObservationTermCfg | None]]:
        if isinstance(self.observations, dict):
            groups = {name: group for name, group in self.observations.items() if group is not None}
        elif isinstance(self.observations, ManagerObservationsCfg):
            groups = self.observations.to_dict()
        else:
            raise TypeError(
                "Manager observation config must be a dict or "
                f"ManagerObservationsCfg, got {type(self.observations).__name__}."
            )

        return groups

    def observation_cfgs(self) -> dict[str, dict[str, ObservationTermCfg]]:
        return {
            name: (
                group.to_dict()
                if isinstance(group, ManagerObservationGroupCfg)
                else manager_group_to_dict(
                    group, ManagerObservationGroupCfg, ObservationTermCfg, label=f"observation group {name}"
                )
            )
            for name, group in self.observation_group_cfgs().items()
        }

    def functional_parameters(self) -> Iterator[dict[str, Any]]:
        """Declare functional dependencies before the simulator compiles the model."""
        for term in self.event_cfgs().values():
            if isinstance(term, FuncEventCfg):
                yield bind_functional_params(term.func, term.params, runtime_parameters=2)
        for group in self.observation_cfgs().values():
            for term in group.values():
                if isinstance(term, FuncObservationCfg):
                    yield bind_functional_params(term.func, term.params)

    def validate_for_control(self) -> None:
        """Validate direct construction and the control period."""
        self.validate()
        if not isfinite(self.ctrl_dt) or not isclose(self.ctrl_dt, self.sim_substeps * self.sim.dt):
            raise ValueError("ctrl_dt must be a positive integer multiple of sim.dt")
        for name, event in self.event_cfgs().items():
            if event.mode == "episode_reset":
                raise ValueError(f"events.{name} uses episode_reset and requires ManagerBasedRLEnv")


class _ManagerFrontend(RegisteredEnv):
    """Shared metadata and rendering. Each frontend controls its own step and reset."""

    _runtime: ManagerRuntime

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
        return cls(cfg, num_envs=num_envs, backend=backend, seed=seed, **output)

    def _init_owned_state(self) -> None:
        started = perf_counter()
        name = type(self).__name__
        if not self._runtime._observations_ready:
            logger.info("Manager env %r startup begin: num_envs=%d", name, self.num_envs)
        self._runtime._init_owned_state()
        logger.info("Manager env %r owned state ready in %.3fs", name, perf_counter() - started)

    @property
    def sim(self) -> SimBackend:
        return self._runtime.sim

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._runtime._action_manager.space

    @property
    def observation_spec(self) -> ObservationSpec:
        if not self._runtime._observations_ready:
            raise RuntimeError("Manager observation_spec is available after reset().")
        return self._runtime._observation_manager.spec

    @property
    def action_terms(self) -> Mapping[str, ActionTerm]:
        """Borrow action runtimes without exposing structural mutation."""
        return MappingProxyType(self._runtime._action_manager.terms)

    @property
    def command_terms(self) -> Mapping[str, CommandTerm]:
        """Borrow command runtimes without exposing structural mutation."""
        return MappingProxyType(self._runtime._command_manager.terms)

    @property
    def manager_layout(self) -> ManagerLayout:
        return self._runtime.program.layout

    @property
    def observation_groups(self) -> Mapping[str, ObservationGroupEntry]:
        """Return the initialized environment-local runtime observation groups."""
        if not self._runtime._observations_ready:
            raise RuntimeError("Manager observation groups are available after reset().")
        return MappingProxyType(self._runtime._observation_manager.groups)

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
            render_spacing=self.cfg.render_spacing,
        )


class ManagerBasedEnv(_ManagerFrontend):
    """Batch task without episode bookkeeping. Observations are borrowed until the next step/reset."""

    def __init__(
        self,
        cfg: ManagerBasedEnvCfg,
        num_envs: int = 1,
        backend: str | None = None,
        seed: int | None = None,
        *,
        headless: bool = False,
        record: RecordConfig | None = None,
    ) -> None:
        if not isinstance(cfg, ManagerBasedEnvCfg):
            raise TypeError("ManagerBasedEnv requires ManagerBasedEnvCfg")
        cfg.validate_for_control()
        self._cfg = cfg
        self._num_envs = num_envs
        self.perf = Perf()
        self._common_steps = torch.zeros((), dtype=torch.long)
        self._codes = torch.zeros(num_envs, dtype=torch.int32)
        self._failed = torch.zeros(num_envs, dtype=torch.bool)
        self._needs_reset = False
        self._runtime = ManagerRuntime(
            cfg,
            num_envs,
            backend,
            seed,
            render=RenderConfig(headless, record),
            perf=self.perf,
            common_steps=self._common_steps,
            sim_failed=self._failed,
        )

    @property
    def cfg(self) -> ManagerBasedEnvCfg:
        return self._cfg

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def device(self) -> torch.device:
        return self._common_steps.device

    def device_context(self) -> AbstractContextManager[object]:
        return execution_device_context(self.device)

    @property
    def common_steps(self) -> torch.Tensor:
        return self._common_steps

    @property
    def is_initialized(self) -> bool:
        return self._runtime._observations_ready

    def reset(self, env_ids: torch.Tensor | None = None) -> EnvObs:
        """Restart selected task rows and publish one full batch. No physical time elapses."""
        runtime = self._runtime
        if env_ids is None:
            self._codes.zero_()
            self._failed.zero_()
            self._init_owned_state()
            ids = runtime._manager_context.env_id
        else:
            if self._needs_reset or not self.is_initialized:
                raise RuntimeError("Call reset() without row IDs before resetting selected environments.")
            ids = normalize_reset_ids(env_ids, self.device)
            if not ids.numel():
                return runtime._observation_manager.observation
        runtime._reset_task_rows(ids)
        runtime._reset_sim_rows(ids, torch.ones_like(ids, dtype=torch.bool))
        if env_ids is None:
            runtime._finalize_initial_state()
        runtime._observation_manager.commit()
        self._needs_reset = False
        return runtime._observation_manager.observation

    @perf_root("step")
    def step(self, actions: torch.Tensor) -> EnvObs:
        """Advance one control interval, preserving command and sensor history across sim-only resets."""
        if self._needs_reset:
            raise RuntimeError("Call reset() after a failed physics step.")
        if not self.is_initialized:
            self.reset()
        runtime = self._runtime
        runtime._sim_reset_requested.zero_()
        with self.perf.scope("apply_action"):
            runtime._apply_actions(actions)
        with self.perf.scope("physics"):
            runtime._advance_physics(self._codes)
            torch.ne(self._codes, 0, out=self._failed)
            if self._failed.any():
                self._needs_reset = True
                rows = self._failed.nonzero().flatten()
                raise RuntimeError(
                    f"Physics failed for rows {rows.tolist()} with codes {self._codes[rows].tolist()}. Call reset()."
                )
        runtime._refresh_sim_reads()
        runtime.advance_task()
        self._common_steps.add_(1)
        ids = runtime._sim_reset_requested[:, 0].nonzero().flatten()
        if ids.numel():
            runtime._reset_sim_rows(ids, torch.zeros_like(ids, dtype=torch.bool))
        runtime._observation_manager.begin_step()
        runtime._observation_manager.commit()
        return runtime._observation_manager.observation
