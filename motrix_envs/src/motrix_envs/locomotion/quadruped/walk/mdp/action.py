# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Residual position targets with Manager-owned raw action history."""

import math
from functools import cached_property

import gymnasium as gym
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.mdp.action_space import asymmetric_residual_action_space
from motrix_env_core.sim.model import ActuatorJointPositionQuery, SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.write import SimWrite


class QuadrupedPositionAction(ActionTerm):
    def __init__(self, action_scale: float) -> None:
        super().__init__()
        if not math.isfinite(action_scale) or action_scale <= 0.0:
            raise ValueError("Quadruped action scale must be finite and positive")
        self.action_scale = action_scale

    @cached_property
    def action_space(self) -> gym.spaces.Box:
        return asymmetric_residual_action_space(self.sim["range"].T, self.sim["default_position"], self.action_scale)

    def _process(self, actions: torch.Tensor) -> None:
        self.sim["ctrl"].copy_(self.sim["default_position"] + self.action_scale * actions)


@configclass(kw_only=True)
class QuadrupedPositionActionCfg(ActionCfg):
    action_scale: float = 0.25
    key_pose: str = "default"

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        if self.actuators is None:
            raise ValueError("Quadruped position action requires an actuator selection")
        return {
            "range": self.actuators.range,
            "default_position": ActuatorJointPositionQuery(selection=self.actuators, key_pose=self.key_pose),
            "ctrl": self.actuators.write.ctrl,
        }

    def __call__(self, ctx: BuildContext) -> QuadrupedPositionAction:
        return QuadrupedPositionAction(self.action_scale)
