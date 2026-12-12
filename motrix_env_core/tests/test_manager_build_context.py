# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Numerical term construction consumes static declarations, not runtime terms."""

from dataclasses import dataclass

import gymnasium as gym
import torch
from test_functional_terms import _context

from motrix_env_core.manager.actions import ActionTerm
from motrix_env_core.manager.commands import CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.env import ManagerBasedEnvCfg
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.manager.resolver import ManagerTermResolver, infer_observation_size
from motrix_env_core.manager.terminations import TerminationManager, TerminationTerm, TerminationTermCfg
from motrix_env_core.mdp.observations import actions_obs, command_obs
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import SimModel


class MutableAction(ActionTerm):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.action_space = gym.spaces.Box(-1.0, 1.0, (width,))
        self._bind({}, 1, 17)
        self.offset = torch.zeros(1, width)
        self.output = torch.zeros(1, width)

    def _process(self, actions: torch.Tensor) -> None:
        self.output.copy_(actions + self.offset)

    def _reset(self, ids: torch.Tensor) -> None:
        pass


@dataclass(frozen=True, slots=True)
class Goal(CommandTerm):
    def update(self, ctx: ManagerContext) -> None:
        pass

    def advance(self, ctx: ManagerContext) -> None:
        pass

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        pass


def test_host_action_and_command_terms_build_observation_widths_without_environment() -> None:
    cfg = ManagerBasedEnvCfg()
    ctx = BuildContext(
        cfg=cfg,
        num_envs=1,
        seed=17,
        actions=dict({"residual": MutableAction(7)}),
        commands=dict({"reference": Goal(torch.zeros(1, 11))}),
    )
    runtime = _context()
    runtime.env_id = torch.arange(1)
    runtime.actions = {"residual": ctx.actions["residual"].state}
    runtime.commands = ctx.commands
    for observation_cfg, width in (
        (FuncObservationCfg(func=actions_obs, params={"action_name": "residual"}), 7),
        (FuncObservationCfg(func=command_obs, params={"command_name": "reference"}), 11),
    ):
        call = ManagerTermResolver().resolve_observation("policy", "state", observation_cfg(ctx))
        assert infer_observation_size(call, runtime) == width
        assert call.invoke(runtime).shape == (1, width)
    assert ctx.cfg is cfg
    assert (ctx.num_envs, ctx.seed) == (1, 17)
    # Concrete task-owned host data remains available without a second schema.
    ctx.actions["residual"].offset.fill_(0.25)
    ctx.actions["residual"].process_actions(torch.zeros(1, 7))
    torch.testing.assert_close(ctx.actions["residual"].output, torch.full((1, 7), 0.25))
    independent = MutableAction(7)
    torch.testing.assert_close(independent.offset, torch.zeros(1, 7))
    assert independent.state.action_queue.data_ptr() != ctx.actions["residual"].state.action_queue.data_ptr()


def test_explicit_model_is_borrowed() -> None:
    ctx = BuildContext(
        cfg=ManagerBasedEnvCfg(),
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
    ctx = BuildContext(cfg=ManagerBasedEnvCfg(), num_envs=3, seed=17, actions={}, commands={})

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
