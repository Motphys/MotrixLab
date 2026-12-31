# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Standalone numerical terms bind caller-owned batches without a ManagerBasedRLEnv."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import pytest
import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.observations import ObsTerm
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.resolver import CommandUpdateHook
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.resolver import RLManagerTermResolver
from motrix_env_core.rl.manager.rewards import RewardTerm
from motrix_env_core.rl.manager.terminations import TerminationTerm
from motrix_env_core.sim.read import JointPositionQuery
from motrix_env_core.sim.selection.joint import JointSelector


def _context(count: int) -> ManagerContext:
    return RLManagerContext(
        rand=RandomSource(),
        env_id=torch.arange(count),
        actions=dict({}),
        commands=dict({}),
        metrics=dict({}),
        dt=0.02,
        sim_reset_requested=torch.zeros(count, dtype=torch.bool),
        terminated=torch.zeros(count, dtype=torch.bool),
        truncated=torch.zeros(count, dtype=torch.bool),
        sim_failed=torch.zeros(count, dtype=torch.bool),
        episode_steps=torch.zeros(count, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        reward=torch.zeros(count),
    )


def _reward(ctx: RLManagerContext, position: torch.Tensor, scale: float) -> torch.Tensor:
    return position.square().sum(dim=-1) * scale + ctx.reward


def _observation(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
    return position * 2


def _soft_termination(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
    return position[:, 0].sigmoid()


@pytest.mark.parametrize("compiled", [False, True])
def test_resolved_terms_rebind_query_inputs_and_observation_batch_to_each_context(compiled: bool) -> None:
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    resolver = RLManagerTermResolver({query: "position"})
    reward = resolver.resolve_reward("energy", RewardTerm(_reward, query, 3.0))
    observation = resolver.resolve_observation("policy", "position", ObsTerm(_observation, query))
    invoke_reward = torch.compile(reward.invoke, backend="eager", fullgraph=True) if compiled else reward.invoke
    invoke_observation = (
        torch.compile(observation.invoke, backend="eager", fullgraph=True) if compiled else observation.invoke
    )
    observe = torch.compile(observation.observe, backend="eager", fullgraph=True) if compiled else observation.observe
    first = _context(2)
    second = _context(3)
    second.reward.fill_(1.0)
    first_inputs = {"position": torch.tensor([[1.0], [2.0]])}
    second_inputs = {"position": torch.tensor([[4.0], [5.0], [6.0]])}

    torch.testing.assert_close(invoke_reward(first, sim_states=first_inputs), torch.tensor([3.0, 12.0]))
    torch.testing.assert_close(invoke_reward(second, sim_states=second_inputs), torch.tensor([49.0, 76.0, 109.0]))
    first_out = invoke_observation(first, sim_states=first_inputs)
    torch.testing.assert_close(first_out, torch.tensor([[2.0], [4.0]]))
    second_out = invoke_observation(second, sim_states=second_inputs)
    torch.testing.assert_close(second_out, torch.tensor([[8.0], [10.0], [12.0]]))
    published = torch.empty(2, 1)
    observe(first, published, sim_states=first_inputs)
    torch.testing.assert_close(published, first_out)
    published = torch.empty(3, 1)
    observe(second, published, sim_states=second_inputs)
    torch.testing.assert_close(published, second_out)


@pytest.mark.parametrize("compiled", [False, True])
def test_resolved_function_uses_explicit_inputs_without_context_or_resolution_time_execution(compiled: bool) -> None:
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    calls: list[torch.Tensor] = []

    def numerical(inputs: Mapping[str, torch.Tensor], offset: torch.Tensor, *, scale: float) -> torch.Tensor:
        calls.append(inputs["position"])
        return inputs["position"] * scale + offset

    offset = torch.tensor([[0.5]])
    call = RLManagerTermResolver({query: "position"}).resolve_function(
        numerical, ({"position": query}, offset), {"scale": 2.0}
    )
    assert calls == []
    invoke = torch.compile(call.invoke, backend="eager", fullgraph=True) if compiled else call.invoke
    for value in (1.0, 3.0):
        position = torch.full((2, 1), value, requires_grad=True)
        result = invoke(sim_states={"position": position})
        torch.testing.assert_close(result, position * 2 + offset)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), position)[0], torch.full_like(position, 2.0))
    assert len(calls) == 2


def test_standalone_soft_termination_preserves_probabilities_and_gradients() -> None:
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    call = RLManagerTermResolver({query: "position"}).resolve_termination(
        "failure", TerminationTerm(_soft_termination, query)
    )
    position = torch.tensor([[0.0], [0.0]], requires_grad=True)
    probability = call.invoke(_context(2), sim_states={"position": position})

    torch.testing.assert_close(probability, torch.full((2,), 0.5))
    probability.sum().backward()
    torch.testing.assert_close(position.grad, torch.full((2, 1), 0.25))


def test_term_resolver_rejects_an_undeclared_query() -> None:
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    with pytest.raises(ValueError, match="no declared input binding"):
        RLManagerTermResolver().resolve_reward("energy", RewardTerm(_reward, query, 3.0))


def test_term_resolver_rejects_missing_context_annotation() -> None:
    def untyped(ctx) -> torch.Tensor:
        return torch.ones(1)

    with pytest.raises(TypeError, match="annotate its first parameter as ManagerContext"):
        RLManagerTermResolver().resolve_termination("failure", TerminationTerm(untyped))


def test_term_resolver_rejects_wrong_observation_output_annotation() -> None:
    def wrong_output(ctx: ManagerContext) -> float:
        pass

    with pytest.raises(TypeError, match="return"):
        RLManagerTermResolver().resolve_observation("policy", "position", ObsTerm(wrong_output))


def test_term_resolver_rejects_missing_dispatch_argument() -> None:
    with pytest.raises(TypeError, match="positional args"):
        RLManagerTermResolver().resolve_reward("energy", RewardTerm(_reward, 3.0))


@pytest.mark.parametrize("compiled", [False, True])
def test_command_update_reads_each_receivers_bound_sim(compiled: bool) -> None:
    @dataclass
    class Receiver:
        command: torch.Tensor
        sim: dict[str, torch.Tensor]

        def update(self, ctx: RLManagerContext) -> None:
            self.command.copy_(self.sim["position"] + ctx.reward[:, None])

    hook = CommandUpdateHook("target", Receiver.update)
    invoke = torch.compile(hook.invoke, backend="eager", fullgraph=True) if compiled else hook.invoke
    first, second = _context(2), _context(2)
    first_receiver = Receiver(torch.zeros(2, 1), {"position": torch.ones(2, 1)})
    second_receiver = Receiver(torch.zeros(2, 1), {"position": torch.full((2, 1), 2.0)})
    first.commands = {"target": first_receiver}
    second.commands = {"target": second_receiver}
    second.reward.fill_(3.0)
    invoke(first)
    invoke(second)
    torch.testing.assert_close(first_receiver.command, torch.ones(2, 1))
    torch.testing.assert_close(second_receiver.command, torch.full((2, 1), 5.0))


def test_prebuilt_kernel_data_follows_term_device_without_mutating_input() -> None:
    @dataclass(frozen=True)
    class Weights:
        values: Mapping[str, torch.Tensor]
        bias: torch.Tensor = field(init=False, default_factory=lambda: torch.zeros(3))

    def weighted(x: torch.Tensor, weights: Weights) -> torch.Tensor:
        return x * weights.values["scale"] + weights.bias

    source = torch.ones(3)
    weights = Weights({"scale": source})
    with torch.device("meta"):
        call = RLManagerTermResolver().resolve_function(weighted, (source, weights))
        assert call.invoke().device.type == "meta"
    assert weights.values["scale"] is source
    assert weights.bias.device.type == "cpu"
    assert source.device.type == "cpu"
