# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Numerical term construction consumes static declarations, not runtime terms."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import gymnasium as gym
import torch
from test_functional_terms import _context

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionManager, ActionTerm
from motrix_env_core.manager.commands import CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.manager.resolver import ManagerTermResolver, infer_observation_size
from motrix_env_core.mdp.observations import actions_obs, command_obs
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.terminations import TerminationManager, TerminationTerm, TerminationTermCfg
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import SimModel


@dataclass(frozen=True)
class ResidualAction(ActionTerm):
    offset: torch.Tensor
    output: torch.Tensor

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        self.output.copy_(actions + self.offset)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.output[env_ids] = 0


@configclass
class ResidualCfg(ActionCfg):
    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, (7,))

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        offset = torch.full((ctx.num_envs, 7), 0.25)
        return ResidualAction(offset, torch.zeros_like(offset))


@dataclass(frozen=True, slots=True)
class Goal(CommandTerm):
    def update(self, ctx: ManagerContext) -> None:
        pass

    def advance(self, ctx: ManagerContext) -> None:
        pass

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        pass


def test_action_and_command_terms_build_observation_widths_without_environment() -> None:
    cfg = ManagerBasedRLEnvCfg()
    ctx = BuildContext(
        cfg=cfg,
        num_envs=1,
        seed=17,
        actions={},
        commands=dict({"reference": Goal(torch.zeros(1, 11))}),
    )
    manager = ActionManager({"residual": ResidualCfg(actuators=None)}, ctx, SceneEntityMap(), {"residual": {}})
    ctx = replace(ctx, actions=manager.terms)
    runtime = replace(_context(), env_id=torch.arange(1), actions=ctx.actions, commands=ctx.commands)
    for observation_cfg, width in (
        (FuncObservationCfg(func=actions_obs, params={"action_name": "residual"}), 7),
        (FuncObservationCfg(func=command_obs, params={"command_name": "reference"}), 11),
    ):
        call = ManagerTermResolver().resolve_observation("policy", "state", observation_cfg(ctx))
        assert infer_observation_size(call, runtime) == width
        assert call.invoke(runtime).shape == (1, width)
    assert ctx.cfg is cfg
    assert (ctx.num_envs, ctx.seed) == (1, 17)


def test_compiled_context_reads_live_processed_and_raw_actions() -> None:
    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), num_envs=2, seed=17, actions={}, commands={})
    manager = ActionManager({"residual": ResidualCfg(actuators=None)}, ctx, SceneEntityMap(), {"residual": {}})
    runtime = replace(_context(), actions=manager.terms)

    def step(actions: torch.Tensor, context: ManagerContext) -> tuple[torch.Tensor, torch.Tensor]:
        manager.process_actions(context, actions)
        term = context.actions["residual"]
        return term.output.clone(), term.current()

    compiled = torch.compile(step, backend="eager", fullgraph=True)
    for value in (0.5, -0.5):
        actions = torch.full((2, 7), value)
        output, raw = compiled(actions, runtime)
        torch.testing.assert_close(output, torch.full_like(actions, value + 0.25))
        torch.testing.assert_close(raw, torch.full_like(actions, value))
    manager.reset(torch.tensor([1]))
    term = runtime.actions["residual"]
    torch.testing.assert_close(term.output[:, 0], torch.tensor([-0.25, 0.0]))
    torch.testing.assert_close(term.current()[:, 0], torch.tensor([-0.5, 0.0]))


def test_explicit_model_is_borrowed() -> None:
    ctx = BuildContext(
        cfg=ManagerBasedRLEnvCfg(),
        num_envs=1,
        seed=17,
        actions=dict({}),
        commands=dict({}),
    )
    model = SimModel(entity_map=SceneEntityMap(), query_values={})
    resolved = BuildContext(
        cfg=ctx.cfg,
        num_envs=ctx.num_envs,
        seed=ctx.seed,
        actions=ctx.actions,
        commands=ctx.commands,
        model=model,
    )
    assert resolved.model is model


def test_termination_manager_builds_from_explicit_context_without_environment() -> None:
    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), num_envs=3, seed=17, actions={}, commands={})

    def terminate(context: ManagerContext) -> torch.Tensor:
        return context.env_id == 0

    class LimitCfg(TerminationTermCfg):
        def __call__(self, context: BuildContext) -> TerminationTerm:
            assert context is ctx
            return TerminationTerm(terminate, metric_names=("limit_value",))

    manager = TerminationManager({"limit": LimitCfg()}, ctx)
    assert tuple(manager.terms) == ("limit",)
    assert manager.terminated.shape == (3,)
    assert not bool(manager.terminated.any())
    assert manager.metrics["limit_value"].shape == (3, 1)
