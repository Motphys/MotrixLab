# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Tensor-only joint-position actions with declarative simulator inputs."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.mdp.action_space import joint_position_action_space_from_ctrl_ranges
from motrix_env_core.sim.model import ActuatorJointPositionQuery, SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.write import SimWrite


@dataclass(frozen=True)
class JointPositionActionTerm(ActionTerm):
    action_offsets: torch.Tensor
    action_scales: torch.Tensor
    ctrl_range: torch.Tensor

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        targets = actions * self.action_scales + self.action_offsets
        self.sim["ctrl"].copy_(torch.clamp(targets, min=self.ctrl_range[:, 0], max=self.ctrl_range[:, 1]))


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
            "ctrl_range": self.actuators.default_range,
            "ctrl": self.actuators.write.ctrl,
        }
        if self.use_default_offset:
            declarations["default_position"] = ActuatorJointPositionQuery(selection=self.actuators, key_pose="default")
        if self.action_scales_by_effort_limit_over_p_gain:
            declarations["kp"] = self.actuators.default_kp
            declarations["force_range"] = self.actuators.default_force_range
        return declarations

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        if not math.isfinite(self.action_scale) or self.action_scale <= 0.0:
            raise ValueError("JointPositionActionCfg requires a positive and finite action_scale")
        if self.action_scales_by_effort_limit_over_p_gain:
            force_range = model["force_range"]
            if not torch.isfinite(force_range).all():
                raise ValueError("JointPositionActionTerm force_range must contain two finite values")
            effort = force_range.abs().amax(dim=1)
            if (effort <= 0.0).any():
                raise ValueError("JointPositionActionTerm force_range must define a positive effort limit")
        offset, scales = self._offset_and_scales(model)
        return joint_position_action_space_from_ctrl_ranges(model["ctrl_range"], offset, scales)

    def _offset_and_scales(self, model: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        bounds = model["ctrl_range"]
        offset = (
            model["default_position"] if self.use_default_offset else bounds.new_full((bounds.shape[0],), self.offset)
        )
        if self.action_scales_by_effort_limit_over_p_gain:
            force_range = model["force_range"]
            effort = force_range.abs().amax(dim=1)
            kp = model["kp"]
            safe_kp = torch.where(kp == 0.0, torch.ones_like(kp), kp)
            scales = torch.where(kp == 0.0, torch.zeros_like(kp), self.action_scale * effort / safe_kp)
        else:
            scales = torch.full_like(offset, self.action_scale)
        return offset, scales

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> JointPositionActionTerm:
        offset, scales = self._offset_and_scales(model)
        return JointPositionActionTerm(offset, scales, model["ctrl_range"])


__all__ = ["JointPositionActionCfg"]
