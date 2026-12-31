# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Evaluation consumes the current command frame before advancing persistent state."""

from dataclasses import dataclass
from unittest.mock import Mock

import pytest
import torch

from motrix_env_core.base import EnvCfg
from motrix_env_core.manager.actions import ActionManager
from motrix_env_core.manager.commands import CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventManager
from motrix_env_core.manager.observations import ObservationManager
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.resolver import CommandAdvanceHook, CommandUpdateHook, TermCall
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.executor import TorchRLManagerExecutor
from motrix_env_core.rl.manager.kernel import EvaluationOutputs
from motrix_env_core.rl.manager.resolver import (
    ResolvedRLManagerProgram,
    RLManagerLayout,
    ScalarTermLayout,
    TerminationTermCall,
)


@dataclass(frozen=True)
class _FrameCommand(CommandTerm):
    diagnostics: bool

    def update(self, ctx: ManagerContext) -> None:
        if self.diagnostics:
            # An extra read-only consumer must not change which frame terms see.
            ctx.metrics["quaternion"].copy_(self.command[:, :4].square().sum(dim=1))
            ctx.metrics["scalar"].copy_(self.command[:, 4])

    def advance(self, ctx: RLManagerContext) -> None:
        ctx.metrics["advance_reward"].copy_(ctx.reward)
        # Alternate between orthogonal unit quaternions and opposite scalar signs.
        self.command[:, :4].copy_(self.command[:, [1, 0, 3, 2]])
        self.command[:, 4].neg_()

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        pass


def _quaternion_reward(ctx: ManagerContext) -> torch.Tensor:
    quaternion = ctx.commands["frame"].command[:, :4]
    return quaternion[:, 0].square()


def _scalar_reward(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["frame"].command[:, 4]


def _termination_reward(ctx: RLManagerContext) -> torch.Tensor:
    return ctx.terminated.to(torch.float32)


def _quaternion_mask(ctx: ManagerContext) -> torch.Tensor:
    quaternion = ctx.commands["frame"].command[:, :4]
    return quaternion[:, 0].square() < 0.5


def _scalar_mask(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["frame"].command[:, 4] < 0


@pytest.mark.parametrize("compile", [False, pytest.param(True, marks=pytest.mark.slow, id="inductor")])
@pytest.mark.parametrize("diagnostics", [False, True])
def test_evaluate_reads_current_frame_before_advance(compile: bool, diagnostics: bool) -> None:
    # Each lane distinguishes quaternion and scalar reads; the second evaluate
    # reverses both, exercising cached kernels against the live persistent state.
    current = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0, -1.0]])
    following = torch.tensor([[0.0, 1.0, 0.0, 0.0, -1.0], [1.0, 0.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.0, 0.0, 1.0]])
    command = _FrameCommand(command=current.clone(), diagnostics=diagnostics)
    outputs = EvaluationOutputs(
        reward=torch.zeros(3), terminated=torch.zeros(3, dtype=torch.bool), truncated=torch.zeros(3, dtype=torch.bool)
    )
    ctx = RLManagerContext(
        env_id=torch.arange(3),
        actions={},
        commands={"frame": command},
        metrics={
            "advance_reward": torch.empty(3),
            "quaternion": torch.full((3,), float("nan")),
            "scalar": torch.full((3,), float("nan")),
        },
        dt=0.25,
        sim_reset_requested=torch.zeros(3, dtype=torch.bool),
        terminated=outputs.terminated,
        truncated=outputs.truncated,
        sim_failed=torch.zeros(3, dtype=torch.bool),
        episode_steps=torch.zeros(3, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        rand=RandomSource(),
        reward=outputs.reward,
    )
    program = ResolvedRLManagerProgram(
        sim_states={},
        layout=RLManagerLayout(
            sim_states=(),
            actions=(),
            observations={},
            rewards=tuple(
                ScalarTermLayout(name, index) for index, name in enumerate(("quaternion", "scalar", "terminated"))
            ),
            terminations=(ScalarTermLayout("quaternion", 0), ScalarTermLayout("scalar", 1)),
            metric_fields=(),
            metric_terms=(),
        ),
        context=ctx,
        command_updates=(CommandUpdateHook("frame", _FrameCommand.update),),
        rewards=(
            TermCall(_quaternion_reward, ()),
            TermCall(_scalar_reward, ()),
            TermCall(_termination_reward, ()),
        ),
        terminations=(
            TerminationTermCall(_quaternion_mask, ()),
            TerminationTermCall(_scalar_mask, (), time_out=True),
        ),
        command_advances=(CommandAdvanceHook("frame", _FrameCommand.advance),),
        observations={},
    )
    runtime = TorchRLManagerExecutor(
        program,
        reward_weights=torch.tensor([2.0, 0.5, 3.0]),
        action_manager=Mock(spec=ActionManager),
        event_manager=EventManager(
            {}, BuildContext(cfg=EnvCfg(), actions={}, commands=ctx.commands, num_envs=3, seed=0)
        ),
        observation_manager=Mock(spec=ObservationManager),
        compile=compile,
    )
    weighted = torch.empty(3, 3)
    masks = torch.empty(3, 2, dtype=torch.bool)
    buffers = (weighted, masks)
    expected_frames = (
        (
            following,
            [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, -1.0, 0.0]],
            [[False, False], [True, False], [False, True]],
        ),
        (current, [[0.0, -1.0, 1.0], [1.0, -1.0, 0.0], [0.0, 1.0, 1.0]], [[True, True], [False, True], [True, False]]),
    )
    failed = ctx.sim_failed
    for next_frame, raw_values, mask_values in expected_frames:
        before = command.command.clone()
        runtime.evaluate(runtime.reward_weights, buffers, outputs)

        expected_weighted = torch.tensor(raw_values) * torch.tensor([2.0, 0.5, 3.0]) * 0.25
        expected_masks = torch.tensor(mask_values)
        torch.testing.assert_close(weighted, expected_weighted)
        expected_reward = expected_weighted.sum(dim=1).masked_fill(failed, 0.0)
        torch.testing.assert_close(outputs.reward, expected_reward)
        torch.testing.assert_close(ctx.metrics["advance_reward"], expected_reward)
        failed[1] = True
        torch.testing.assert_close(masks, expected_masks)
        torch.testing.assert_close(outputs.terminated, expected_masks[:, 0])
        torch.testing.assert_close(outputs.truncated, expected_masks[:, 1])
        torch.testing.assert_close(command.command, next_frame)
        if diagnostics:
            torch.testing.assert_close(ctx.metrics["quaternion"], before[:, :4].square().sum(dim=1))
            torch.testing.assert_close(ctx.metrics["scalar"], before[:, 4])
