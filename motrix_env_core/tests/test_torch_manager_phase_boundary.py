# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Evaluation consumes the current command frame before advancing persistent state."""

from dataclasses import dataclass

import pytest
import torch

from motrix_env_core.manager.commands import CommandTerm
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.kernel import EvaluationOutputs
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.resolver import (
    CommandAdvanceHook,
    CommandUpdateHook,
    ManagerLayout,
    ResolvedManagerProgram,
    RewardTermCall,
    ScalarTermLayout,
    TerminationTermCall,
)
from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_core.torch_manager.runtime import TorchManagerRuntime


@dataclass(frozen=True)
class _FrameCommand(CommandTerm):
    diagnostics: bool

    def update(self, ctx: ManagerContext) -> None:
        if self.diagnostics:
            # An extra read-only consumer must not change which frame terms see.
            ctx.metrics["quaternion"].copy_(self.command[:, :4].square().sum(dim=1))
            ctx.metrics["scalar"].copy_(self.command[:, 4])

    def advance(self, ctx: ManagerContext) -> None:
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


def _termination_reward(ctx: ManagerContext) -> torch.Tensor:
    return ctx.terminated.to(torch.float32)


def _quaternion_mask(ctx: ManagerContext) -> torch.Tensor:
    quaternion = ctx.commands["frame"].command[:, :4]
    return quaternion[:, 0].square() < 0.5


def _scalar_mask(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["frame"].command[:, 4] < 0


class _EmptyReads(ReadProgram):
    """No simulator inputs are needed for a command-only manager program."""

    @property
    def arena_bytes(self) -> int:
        return 0

    @property
    def keys(self) -> tuple[str, ...]:
        return ()

    def query(self, key: str) -> SimDataQuery:
        raise KeyError(key)

    def view(self, key: str) -> torch.Tensor:
        raise KeyError(key)

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        pass


@dataclass(frozen=True)
class _RewardWeight:
    weight: float


@dataclass(frozen=True)
class _RuntimeCfg:
    def reward_cfgs(self) -> dict[str, _RewardWeight]:
        return {"quaternion": _RewardWeight(2.0), "scalar": _RewardWeight(0.5), "terminated": _RewardWeight(3.0)}


@dataclass(frozen=True)
class _RuntimeEnv:
    """Only the construction inputs used by the numerical executor."""

    num_envs: int
    cfg: _RuntimeCfg
    sim_reset_terms: tuple[str, ...] = ()


@pytest.mark.parametrize("compile", [False, pytest.param(True, marks=pytest.mark.slow, id="inductor")])
@pytest.mark.parametrize("diagnostics", [False, True])
def test_evaluate_reads_current_frame_before_advance(compile: bool, diagnostics: bool) -> None:
    # Each lane distinguishes quaternion and scalar reads; the second evaluate
    # reverses both, exercising cached kernels against the live persistent state.
    current = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0, -1.0]])
    following = torch.tensor([[0.0, 1.0, 0.0, 0.0, -1.0], [1.0, 0.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.0, 0.0, 1.0]])
    command = _FrameCommand(command=current.clone(), diagnostics=diagnostics)
    outputs = EvaluationOutputs(reward=torch.zeros(3), terminated=torch.zeros(3, dtype=torch.bool))
    ctx = ManagerContext(
        env_id=torch.arange(3),
        actions={},
        commands={"frame": command},
        metrics={"quaternion": torch.full((3,), float("nan")), "scalar": torch.full((3,), float("nan"))},
        sim={},
        dt=0.25,
        sim_reset_requested=torch.zeros(3, dtype=torch.bool),
        terminated=outputs.terminated,
        rand=RandomSource(),
        reward=outputs.reward,
    )
    program = ResolvedManagerProgram(
        sim_data=_EmptyReads(),
        layout=ManagerLayout(
            sim_inputs=(),
            actions=(),
            observations={},
            rewards=tuple(
                ScalarTermLayout(name, index) for index, name in enumerate(("quaternion", "scalar", "terminated"))
            ),
            terminations=(ScalarTermLayout("quaternion", 0), ScalarTermLayout("scalar", 1)),
            metrics=(),
        ),
        context=ctx,
        command_updates=(CommandUpdateHook("frame", _FrameCommand.update),),
        rewards=(
            RewardTermCall(_quaternion_reward, (), 0),
            RewardTermCall(_scalar_reward, (), 1),
            RewardTermCall(_termination_reward, (), 2),
        ),
        terminations=(TerminationTermCall(_quaternion_mask, (), 0), TerminationTermCall(_scalar_mask, (), 1)),
        command_advances=(CommandAdvanceHook("frame", _FrameCommand.advance),),
        command_reset_hooks=(),
        sim_reset_terms=(),
        observations={},
    )
    runtime = TorchManagerRuntime(_RuntimeEnv(3, _RuntimeCfg()), program, compile=compile)
    buffers = (torch.empty(3, 3), torch.empty(3, 3), torch.empty(3, 2, dtype=torch.bool))
    expected_frames = (
        (
            following,
            [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, -1.0, 1.0]],
            [[False, False], [True, False], [False, True]],
        ),
        (current, [[0.0, -1.0, 1.0], [1.0, -1.0, 1.0], [0.0, 1.0, 1.0]], [[True, True], [False, True], [True, False]]),
    )
    for next_frame, raw_values, mask_values in expected_frames:
        before = command.command.clone()
        runtime.evaluate(runtime.reward_weights, buffers, outputs)

        raw = torch.tensor(raw_values)
        weighted = raw * torch.tensor([2.0, 0.5, 3.0]) * 0.25
        masks = torch.tensor(mask_values)
        torch.testing.assert_close(buffers[0], raw)
        torch.testing.assert_close(buffers[1], weighted)
        torch.testing.assert_close(outputs.reward, weighted.sum(dim=1))
        torch.testing.assert_close(buffers[2], masks)
        torch.testing.assert_close(outputs.terminated, masks.any(dim=1))
        torch.testing.assert_close(command.command, next_frame)
        if diagnostics:
            torch.testing.assert_close(ctx.metrics["quaternion"], before[:, :4].square().sum(dim=1))
            torch.testing.assert_close(ctx.metrics["scalar"], before[:, 4])
