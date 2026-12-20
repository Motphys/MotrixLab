# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Residual position targets with Manager-owned raw action history."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.mdp.action_space import asymmetric_residual_action_space
from motrix_env_core.sim.model import ActuatorJointPositionQuery, SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.write import SimWrite


@dataclass(frozen=True)
class QuadrupedPositionAction(ActionTerm):
    default_position: torch.Tensor
    action_scale: float

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        self.sim["ctrl"].copy_(self.default_position + self.action_scale * actions)


@configclass(kw_only=True)
class QuadrupedPositionActionCfg(ActionCfg):
    action_scale: float = 0.25
    key_pose: str = "default"

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        if self.actuators is None:
            raise ValueError("Quadruped position action requires an actuator selection")
        return {
            "range": self.actuators.default_range,
            "default_position": ActuatorJointPositionQuery(selection=self.actuators, key_pose=self.key_pose),
            "ctrl": self.actuators.write.ctrl,
        }

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        if not math.isfinite(self.action_scale) or self.action_scale <= 0.0:
            raise ValueError("Quadruped action scale must be finite and positive")
        return asymmetric_residual_action_space(model["range"].T, model["default_position"], self.action_scale)

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> QuadrupedPositionAction:
        return QuadrupedPositionAction(model["default_position"], self.action_scale)
