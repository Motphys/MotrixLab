# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Tensor-only joint-position actions with declarative simulator inputs."""

import math
from functools import cached_property

import gymnasium as gym
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.mdp.action_space import joint_position_action_space_from_ctrl_ranges
from motrix_env_core.sim.model import ActuatorJointPositionQuery, SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.write import SimWrite


class JointPositionActionTerm(ActionTerm):
    """Derive policy scaling once from bound nominal actuator facts."""

    def __init__(self, cfg: "JointPositionActionCfg") -> None:
        if cfg.actuators is None:
            raise ValueError("JointPositionActionCfg requires a non-empty actuator route.")
        if not math.isfinite(cfg.action_scale) or cfg.action_scale <= 0.0:
            raise ValueError(f"action_scale must be positive and finite, got {cfg.action_scale}")
        super().__init__()
        self._use_default_offset = cfg.use_default_offset
        self._configured_offset = cfg.offset
        self._action_scale = cfg.action_scale
        self._effort_normalized = cfg.action_scales_by_effort_limit_over_p_gain

    @cached_property
    def action_space(self) -> gym.spaces.Box:
        """Finalize offsets and scales once, before read/write views bind."""
        bounds = self.sim["ctrl_range"]
        self._offset = (
            self.sim["default_position"]
            if self._use_default_offset
            else bounds.new_full((bounds.shape[0],), self._configured_offset)
        )
        if self._effort_normalized:
            force_range = self.sim["force_range"]
            if not torch.isfinite(force_range).all():
                raise ValueError("JointPositionActionTerm force_range must contain two finite values")
            effort = force_range.abs().amax(dim=1)
            if (effort <= 0.0).any():
                raise ValueError("JointPositionActionTerm force_range must define a positive effort limit")
            kp = self.sim["kp"]
            safe_kp = torch.where(kp == 0.0, torch.ones_like(kp), kp)
            self._scales = torch.where(kp == 0.0, torch.zeros_like(kp), self._action_scale * effort / safe_kp)
        else:
            self._scales = torch.full_like(self._offset, self._action_scale)
        return joint_position_action_space_from_ctrl_ranges(
            self.sim["ctrl_range"].cpu(), self._offset.cpu(), self._scales.cpu()
        )

    @property
    def action_offsets(self) -> torch.Tensor:
        """Finalized policy offsets, available after manager binding."""
        return self._offset

    @property
    def action_scales(self) -> torch.Tensor:
        """Finalized policy scales, available after manager binding."""
        return self._scales

    def _process(self, actions: torch.Tensor) -> None:
        targets = actions * self._scales + self._offset
        bounds = self.sim["ctrl_range"]
        self.sim["ctrl"].copy_(torch.clamp(targets, min=bounds[:, 0], max=bounds[:, 1]))


@configclass(kw_only=True)
class JointPositionActionCfg(ActionCfg):
    """Joint-position policy scaling with declarative control writes.

    Offsets use the named ``default`` key pose by default, not the initial
    simulator snapshot. Disable ``use_default_offset`` to broadcast ``offset``
    across the selected actuators instead.
    """

    use_default_offset: bool = True
    offset: float = 0.0
    action_scale: float = 0.25
    action_scales_by_effort_limit_over_p_gain: bool = False

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        if self.actuators is None:
            raise ValueError("JointPositionActionCfg requires a non-empty actuator route.")
        declarations: dict[str, SimModelDeclaration | SimDataQuery | SimWrite] = {
            "ctrl_range": self.actuators.range,
            "ctrl": self.actuators.write.ctrl,
        }
        if self.use_default_offset:
            declarations["default_position"] = ActuatorJointPositionQuery(selection=self.actuators, key_pose="default")
        if self.action_scales_by_effort_limit_over_p_gain:
            declarations["kp"] = self.actuators.default_kp
            declarations["force_range"] = self.actuators.force_range
        return declarations

    def __call__(self, ctx: BuildContext) -> JointPositionActionTerm:
        return JointPositionActionTerm(self)


__all__ = ["JointPositionActionCfg"]
