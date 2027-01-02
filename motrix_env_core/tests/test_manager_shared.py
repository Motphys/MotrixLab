# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import pytest
import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.manager.shared import SharedData, SharedDataCfg
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv, ManagerBasedRLEnvCfg


@dataclass(frozen=True)
class _Control(SharedData):
    target: torch.Tensor


@configclass
class _ControlCfg(SharedDataCfg):
    def __call__(self, ctx: BuildContext) -> _Control:
        return _Control(torch.zeros(ctx.num_envs, 1))


@configclass
class _BiasCfg(SharedDataCfg):
    def __call__(self, ctx: BuildContext) -> torch.Tensor:
        assert not ctx.shared and not ctx.commands and not ctx.actions
        return torch.full((ctx.num_envs, 1), float(ctx.seed))


@dataclass(frozen=True)
class _ControlAction(ActionTerm):
    bias: torch.Tensor
    target: torch.Tensor

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        self.target.copy_(actions - self.bias)


@configclass
class _ActionCfg(ActionCfg):
    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, (1,))

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        bias, control = ctx.shared["bias"], ctx.shared["control"]
        assert isinstance(bias, torch.Tensor) and isinstance(control, _Control)
        return _ControlAction(bias, control.target)


def _observe(ctx: ManagerContext) -> torch.Tensor:
    target = ctx.shared["control"].target
    return torch.cat((target, target + ctx.shared["bias"]), dim=1)


def test_shared_storage_across_terms_and_resets() -> None:
    cfg = ManagerBasedRLEnvCfg(
        scene=SceneCfg(),
        shared={"control": _ControlCfg(), "bias": _BiasCfg()},
        actions={"control": _ActionCfg(actuators=None)},
        observations={"policy": {"target": FuncObservationCfg(func=_observe)}},
    )
    env = ManagerBasedRLEnv(cfg, num_envs=2, seed=2)
    other = ManagerBasedRLEnv(cfg, num_envs=2, seed=2)
    env.physics_step = lambda: None
    env.reset()
    other.reset()
    actions = torch.tensor([[0.25], [0.75]])
    expected = torch.cat((actions - 2, actions), dim=1)
    torch.testing.assert_close(env.step(actions).obs.policy, expected)
    env.reset(torch.tensor([0]), sim_reset_ids=torch.tensor([1]))
    observe = torch.compile(_observe, backend="eager", fullgraph=True)
    torch.testing.assert_close(observe(env._runtime._manager_context), expected)
    torch.testing.assert_close(observe(other._runtime._manager_context), torch.tensor([[0.0, 2.0], [0.0, 2.0]]))


def test_shared_invalid_entries_are_rejected_before_consumers() -> None:
    @dataclass(frozen=True)
    class Invalid(SharedData):
        label: str

    @configclass
    class InvalidCfg(SharedDataCfg):
        def __call__(self, ctx: BuildContext) -> SharedData:
            return Invalid("bad")

    cfg = ManagerBasedRLEnvCfg(
        scene=SceneCfg(), shared={"control": InvalidCfg()}, actions={"control": _ActionCfg(actuators=None)}
    )
    with pytest.raises(TypeError, match=r"shared\.control.*label"):
        ManagerBasedRLEnv(cfg)
