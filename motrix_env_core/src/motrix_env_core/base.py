# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import abc
from typing import TYPE_CHECKING

import gymnasium as gym
import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg, validate_scene_cfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.observations import ObservationSpec

if TYPE_CHECKING:
    from motrix_env_core.sim.backend import RecordConfig


@configclass
class EnvCfg:
    """
    Config for the environment

    """

    scene: SceneCfg | None = None
    sim: SimCfg = SimCfg()
    ctrl_dt: float = 0.01
    render_spacing: float = 1.0
    backend: str | None = None
    max_common_steps: int = 0
    """Planned control steps per environment, not a termination limit. Zero means unspecified."""

    @property
    def sim_substeps(self) -> int:
        """
        return the number of simulation steps per control step
        """
        return int(round(self.ctrl_dt / self.sim.dt))

    def validate(self):
        """
        validate the config
        """
        self.sim.validate()
        if type(self.max_common_steps) is not int or self.max_common_steps < 0:
            raise ValueError("max_common_steps must be a non-negative integer")
        if self.sim.dt > self.ctrl_dt:
            raise ValueError("sim.dt must be less than or equal to ctrl_dt")
        if self.scene is None:
            raise ValueError("EnvCfg.scene must be configured")
        validate_scene_cfg(self.scene)

    def for_play(self) -> "EnvCfg":
        """Return the config variant used for play/eval rollouts.

        The default is mode-agnostic (play behaves exactly like train). Envs
        whose play behavior differs override this to return a modified copy
        (e.g. no episode cap, deterministic start, disabled curriculum/noise).
        Keeping the difference on the config makes it the single source of
        truth and keeps the environment itself unaware of any runtime "mode".
        """
        return self


def normalize_reset_ids(env_ids: torch.Tensor, device: torch.device, label: str = "env_ids") -> torch.Tensor:
    if not isinstance(env_ids, torch.Tensor):
        raise TypeError(f"Pass {label} as torch.tensor([...], dtype=torch.long).")
    if env_ids.ndim != 1 or env_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"{label} must be a one-dimensional tensor with an integer dtype.")
    return env_ids.to(device=device, dtype=torch.long)


class ABEnv(abc.ABC):
    @property
    @abc.abstractmethod
    def num_envs(self) -> int:
        """
        return the size of the env if it is vectorized
        """

    @property
    @abc.abstractmethod
    def cfg(self) -> EnvCfg:
        """
        The configuration of the environment
        """

    @property
    @abc.abstractmethod
    def observation_spec(self) -> ObservationSpec:
        """Policy/value frame spaces and their history definitions."""

    @property
    @abc.abstractmethod
    def action_space(self) -> gym.Space:
        """Action space"""


class RegisteredEnv(ABEnv):
    """Construction contract for frontends exposed through the environment registry."""

    @classmethod
    @abc.abstractmethod
    def from_config(
        cls,
        cfg: EnvCfg,
        num_envs: int,
        backend: str | None,
        seed: int | None,
        *,
        headless: bool = False,
        record: "RecordConfig | None" = None,
    ) -> "RegisteredEnv":
        """Apply the frontend's seed semantics and construct one environment."""
