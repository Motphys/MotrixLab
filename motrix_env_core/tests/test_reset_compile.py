# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reset kernels preserve compact/full-batch aliasing and host commit boundaries."""

from collections.abc import Callable
from unittest.mock import Mock

import pytest
import torch

from motrix_env_core.manager.commands import CommandTerm
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.reset import ResetManager, SimResetTerm
from motrix_env_core.manager.resolver import (
    CommandResetHook,
    ResolvedResetProgram,
    ResolvedSimReset,
    SimArg,
    SimResetTermCall,
    WriteArg,
)
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.metrics import MetricsManager
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import JointPositionWrite, WriteProgram


class _Command(CommandTerm):
    def update(self, ctx: ManagerContext) -> None:
        pass

    def advance(self, ctx: ManagerContext) -> None:
        pass

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        self.command[env_ids] += episode_reset[:, None]


def _fill(ctx: ManagerContext, ids: torch.Tensor, source: torch.Tensor, output: torch.Tensor) -> None:
    # Both context and simulator inputs remain full N; output is compact K.
    output.copy_(source[ids] + ctx.commands["goal"].command[ids])


def _make_manager(
    function: Callable[..., None] = _fill,
    *,
    compile: bool = False,
    command_hooks: bool = True,
    arena: bool = False,
    count: int = 8,
) -> tuple[ResetManager, Mock, torch.Tensor]:
    command = _Command(torch.zeros(count, 2))
    ctx = RLManagerContext(
        env_id=torch.arange(count),
        actions={},
        commands={"goal": command},
        metrics={},
        dt=0.01,
        sim_reset_requested=torch.zeros(count, dtype=torch.bool),
        terminated=torch.zeros(count, dtype=torch.bool),
        truncated=torch.zeros(count, dtype=torch.bool),
        sim_failed=torch.zeros(count, dtype=torch.bool),
        episode_steps=torch.zeros(count, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        rand=RandomSource(),
        reward=torch.zeros(count),
    )
    source = torch.arange(count * 2, dtype=torch.float32).reshape(count, 2) + 10
    buffer = torch.zeros(count, 9)[:, 3:5] if arena else torch.zeros_like(source)
    program = Mock(spec=WriteProgram)
    program.buffer.return_value = buffer
    backend = Mock(spec=SimBackend)
    backend.compile_writes.return_value = program
    term = SimResetTerm(
        function,
        writes={"position": JointPositionWrite(selection=JointSelector(entity=None, names=("first", "second")))},
    )
    resolved = ResolvedResetProgram(
        context=ctx,
        sim_states={"source": source},
        command_updates=(),
        episode_reset_calls=(),
        command_reset_hooks=(CommandResetHook("goal", _Command.reset),) if command_hooks else (),
        sim_reset_terms=(
            ResolvedSimReset(SimResetTermCall(function, (SimArg("source"), WriteArg("position"))), "mapping", 0, 1),
        ),
    )
    return (
        ResetManager(
            {"reset": term},
            backend,
            resolved,
            compile=compile,
            reset_metrics=MetricsManager(resolved.context.env_id.numel()).reset,
        ),
        program,
        source,
    )


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("arena", [False, True])
def test_fullgraph_reset_scatter_is_dynamic_and_matches_eager(
    backend: str, arena: bool, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Fullgraph proves terms plus alias-safe scatter share a graph, across K."""
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    original_compile = torch.compile
    graphs: list[torch.fx.GraphModule] = []
    from torch._dynamo.backends.registry import lookup_backend

    compiler = lookup_backend(backend)

    def count_graph(graph: torch.fx.GraphModule, inputs: list[torch.Tensor]) -> Callable:
        graphs.append(graph)
        return compiler(graph, inputs)

    def compile_fullgraph(function: Callable, **kwargs: object) -> Callable:
        return original_compile(function, backend=count_graph, fullgraph=True, dynamic=True)

    monkeypatch.setattr(torch, "compile", compile_fullgraph)
    eager, eager_program, _ = _make_manager(arena=arena)
    compiled, compiled_program, source = _make_manager(compile=True, arena=arena)
    for selection in ([2, 0, 1], [6, 1, 0, 4, 2], [1, 0], [3, 0, 2, 1], [0, 2, 1]):
        ids = torch.tensor(selection, dtype=torch.int32)
        marks = torch.arange(len(selection)) % 2 == 0
        before = compiled.buffers[0].clone()
        eager.reset_sim(ids, marks)
        compiled.reset_sim(ids, marks)
        torch.testing.assert_close(compiled.buffers[0], eager.buffers[0])
        untouched = torch.ones(before.shape[0], dtype=torch.bool)
        untouched[ids.long()] = False
        torch.testing.assert_close(compiled.buffers[0][untouched], before[untouched])
        torch.testing.assert_close(compiled.ctx.commands["goal"].command, eager.ctx.commands["goal"].command)
        expected = source[ids.long()] + compiled.ctx.commands["goal"].command[ids.long()]
        torch.testing.assert_close(compiled.buffers[0][ids.long()], expected)
        # Native calls receive the original host ids, outside the traced graph.
        assert compiled_program.execute.call_args.args[0] is ids
    assert compiled_program.execute.call_count == eager_program.execute.call_count == 5
    assert len(graphs) == 1
    assert any(node.target == "index_copy_" for node in graphs[0].graph.nodes)

    # Torch specializes the degenerate K=1 axis; neither subsequent singleton
    # resets nor a return to the nondegenerate graph should compile again.
    for selection in ([7], [1], [2, 0, 1]):
        ids = torch.tensor(selection, dtype=torch.int32)
        marks = torch.ones(len(selection), dtype=torch.bool)
        eager.reset_sim(ids, marks)
        compiled.reset_sim(ids, marks)
        torch.testing.assert_close(compiled.buffers[0], eager.buffers[0])
    assert len(graphs) == 2


def test_compiled_small_full_batch_reset_allows_shape_specialization() -> None:
    eager, _, _ = _make_manager(count=2)
    compiled, _, source = _make_manager(count=2, compile=True)
    for selection in ([0, 1], [1], [1, 0], [0]):
        ids = torch.tensor(selection)
        marks = torch.ones(len(selection), dtype=torch.bool)
        eager.reset_sim(ids, marks)
        compiled.reset_sim(ids, marks)
        torch.testing.assert_close(compiled.buffers[0], eager.buffers[0])
        torch.testing.assert_close(compiled.buffers[0][ids], source[ids] + compiled.ctx.commands["goal"].command[ids])


@pytest.mark.parametrize("compile", [False, True])
def test_reset_failure_never_commits_partial_outputs(compile: bool) -> None:
    def fail(ctx: ManagerContext, ids: torch.Tensor, source: torch.Tensor, output: torch.Tensor) -> None:
        output.copy_(source[ids])
        raise RuntimeError("reset failed")

    manager, program, _ = _make_manager(fail, compile=compile)
    with pytest.raises(RuntimeError, match="reset failed"):
        manager.reset_sim(torch.tensor([2, 0, 1]), torch.ones(3, dtype=torch.bool))
    program.execute.assert_not_called()


@pytest.mark.parametrize("compile", [False, True])
def test_reset_without_command_hooks_writes_only_selected_rows(compile: bool) -> None:
    manager, program, source = _make_manager(command_hooks=False, compile=compile)
    buffer = manager.buffers[0]
    for selection in ([2, 0, 1], [4, 1, 0, 3, 2], [1, 0], [7], [2, 0, 1]):
        buffer.copy_(torch.arange(buffer.numel()).reshape_as(buffer))
        ids = torch.tensor(selection)
        expected = buffer.clone()
        expected[ids] = source[ids]
        manager.reset_sim(ids, torch.zeros(ids.numel(), dtype=torch.bool))
        torch.testing.assert_close(buffer, expected)
        torch.testing.assert_close(manager.ctx.commands["goal"].command, torch.zeros_like(source))
        assert program.execute.call_args.args[0] is ids
    assert program.execute.call_count == 5


def test_eager_reset_preserves_random_draw_schedule_for_compact_rows() -> None:
    def random_fill(ctx: ManagerContext, ids: torch.Tensor, source: torch.Tensor, output: torch.Tensor) -> None:
        output.copy_(ctx.rand.uniform_like(output))

    manager, _, _ = _make_manager(random_fill)
    torch.manual_seed(123)
    expected = [torch.rand(count, 2) for count in (3, 1, 4)]
    expected_next = torch.rand(2)
    torch.manual_seed(123)
    for selection, values in zip(([2, 0, 1], [6], [3, 1, 0, 2]), expected, strict=True):
        ids = torch.tensor(selection)
        manager.reset_sim(ids, torch.zeros(len(selection), dtype=torch.bool))
        torch.testing.assert_close(manager.buffers[0][ids], values)
    torch.testing.assert_close(torch.rand(2), expected_next)
