# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Event parameter trees bind reads and compact writes without a simulator."""

from collections.abc import Mapping
from unittest.mock import Mock

import pytest
import torch

from motrix_env_core.base import EnvCfg
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventManager, EventTerm, FuncEventCfg
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.reset import ResetManager
from motrix_env_core.manager.resolver import (
    ManagerTermResolver,
    ResolvedResetProgram,
    ResolvedSimReset,
    SimResetTermCall,
)
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.metrics import MetricsManager
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.read import LinkLinearVelocityQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import BodyLinearVelocityWrite, CtrlTargetsWrite, SimWrite, WriteProgram


class _Program(WriteProgram):
    def __init__(self, writes: Mapping[str, SimWrite], state: torch.Tensor) -> None:
        self.buffers = {key: torch.full_like(state, torch.nan) for key in writes}
        self.state = state

    def buffer(self, name: str) -> torch.Tensor:
        return self.buffers[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        ids = torch.arange(self.state.shape[0]) if env_ids is None else env_ids
        for buffer in self.buffers.values():
            self.state[ids] = buffer[ids]


def _context() -> ManagerContext:
    return RLManagerContext(
        env_id=torch.arange(4),
        actions={},
        commands={},
        metrics={},
        dt=0.1,
        sim_reset_requested=torch.zeros(4, dtype=torch.bool),
        terminated=torch.zeros(4, dtype=torch.bool),
        truncated=torch.zeros(4, dtype=torch.bool),
        sim_failed=torch.zeros(4, dtype=torch.bool),
        episode_steps=torch.zeros(4, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        reward=torch.zeros(4),
        rand=RandomSource(),
    )


def _nested_event(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    signals: Mapping[str, Mapping[str, torch.Tensor]],
    outputs: Mapping[str, Mapping[str, torch.Tensor]],
    offset: float = 2.0,
) -> None:
    outputs["root"]["velocity"].copy_(signals["root"]["velocity"][env_ids] + offset)


@pytest.fixture(params=[False, True], ids=["eager", "fullgraph-eager"])
def cheap_compile(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: (
            compile_torch(fn, backend="eager", fullgraph=True, dynamic=kwargs.get("dynamic")) if request.param else fn
        ),
    )


@pytest.mark.parametrize("mode", ["step", "interval", "sim_reset"])
def test_nested_event_reads_full_snapshot_and_writes_selected_rows(mode: str, cheap_compile: None) -> None:
    query = LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names="base"))
    write = BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))
    cfg = FuncEventCfg(
        func=_nested_event,
        params={"signals": {"root": {"velocity": query}}, "outputs": {"root": {"velocity": write}}},
        mode=mode,
        interval_range_s=(1.0, 1.0),
    )
    build = BuildContext(EnvCfg(), actions={}, commands={}, num_envs=4, seed=0)
    state = torch.full((4, 1, 3), -1.0)
    backend = Mock(spec=SimBackend)
    backend.compile_writes.side_effect = lambda writes, **kwargs: _Program(writes, state)
    manager = EventManager({"event": cfg}, build)
    inputs = {"velocity": torch.arange(12, dtype=torch.float32).reshape(4, 1, 3)}
    manager.bind_calls({query: "velocity"}, {}, sim=backend)
    ctx = _context()
    ids = torch.tensor([3, 1])
    if mode == "step":
        declarations = manager.step_write_declarations()["event"]
        assert declarations == {"params['outputs']['root']['velocity']": write}
        program = backend.compile_writes(declarations)
        manager.bind_step_buffers({"event": program.buffers})
        step = torch.compile(manager.apply_step)
        step(ctx, sim_states=inputs)
        program.execute()
        ids = torch.arange(4)
    elif mode == "interval":
        manager.reset(ids)
        manager.apply_interval(ctx, 1.0, sim_states=inputs)
    else:
        sim_reset_terms = manager.sim_reset_terms()
        # Reset calls belong to the reset program, not the event manager.
        # Resolve the declarations while leaving compaction/scattering to ResetManager.
        term = sim_reset_terms["event"]
        resolver = ManagerTermResolver({query: "velocity"})
        call = SimResetTermCall(
            term.dispatch,
            tuple(resolver._resolve_term_arg(arg, path=f"args[{index}]") for index, arg in enumerate(term.args)),
            kwargs={key: resolver._resolve_term_arg(arg, path=f"params[{key!r}]") for key, arg in term.kwargs.items()},
        )
        program = ResolvedResetProgram(
            context=ctx,
            sim_states=inputs,
            command_updates=(),
            episode_reset_calls=(),
            command_reset_hooks=(),
            sim_reset_terms=(ResolvedSimReset(call, "event", 0, 1),),
        )
        reset = ResetManager(
            sim_reset_terms, backend, program, reset_metrics=MetricsManager(program.context.env_id.numel()).reset
        )
        reset.reset_sim(ids, torch.ones(2, dtype=torch.bool))
        first_expected = torch.full_like(state, -1.0)
        first_expected[ids] = inputs["velocity"][ids] + 2.0
        torch.testing.assert_close(state, first_expected)
        # Change both K and query values in place to exercise cached compact
        # views and distinguish the full-N snapshot from K-row write buffers.
        inputs["velocity"].add_(10.0)
        ids = torch.tensor([2, 0, 3])
        reset.reset_sim(ids, torch.ones(3, dtype=torch.bool))
        first_expected[ids] = inputs["velocity"][ids] + 2.0
        torch.testing.assert_close(state, first_expected)
        assert cfg.params["outputs"]["root"]["velocity"] is write
        return
    expected = torch.full_like(state, -1.0)
    expected[ids] = inputs["velocity"][ids] + 2.0
    torch.testing.assert_close(state, expected)
    # Building must leave declarations available for the resolver, not replace
    # them with backend buffers or mutate the user's nested configuration.
    assert cfg.params["outputs"]["root"]["velocity"] is write


@pytest.mark.parametrize(
    "mode,style",
    [
        ("step", "functional"),
        ("interval", "functional-default"),
        ("sim_reset", "custom-positional"),
        ("step", "custom-keyword"),
    ],
)
def test_event_rejects_control_target_writes_before_backend_compilation(mode: str, style: str) -> None:
    """Actuator commands belong to actions, never event parameter trees."""
    control = CtrlTargetsWrite(selection=ActuatorSelector(entity=None, names=("motor",)))

    @configclass(kw_only=True)
    class ControlEventCfg(EventCfg):
        def __call__(self, ctx: BuildContext) -> EventTerm:
            if style == "custom-positional":
                return EventTerm(_parameter_event, {"velocity": control})
            return EventTerm(_native_event, 7.0, kwargs={"velocity": control})

    def default_control(ctx: ManagerContext, env_ids: torch.Tensor, *, output: torch.Tensor = control) -> None:
        output.zero_()

    cfg = (
        FuncEventCfg(
            func=_nested_event,
            params={"signals": {}, "outputs": {"root": {"velocity": control}}},
            mode=mode,
            interval_range_s=(1.0, 1.0),
        )
        if style == "functional"
        else ControlEventCfg(mode=mode, interval_range_s=(1.0, 1.0))
    )
    if style == "functional-default":
        cfg = FuncEventCfg(func=default_control, mode=mode, interval_range_s=(1.0, 1.0))
    with pytest.raises(ValueError, match="actuator controls.*ActionTerm"):
        EventManager(
            {"control": cfg},
            BuildContext(EnvCfg(), actions={}, commands={}, num_envs=4, seed=0),
        )


def _native_event(ctx: ManagerContext, env_ids: torch.Tensor, value: float, *, velocity: torch.Tensor) -> None:
    velocity.fill_(value)


@configclass(kw_only=True)
class _NativeEventCfg(EventCfg):
    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            _native_event,
            7.0,
            kwargs={"velocity": BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))},
        )


def test_custom_event_binds_independent_keyword_write_parameter() -> None:
    build = BuildContext(EnvCfg(), actions={}, commands={}, num_envs=4, seed=0)
    manager = EventManager({"native": _NativeEventCfg(mode="step")}, build)
    manager.bind_calls({}, {}, sim=Mock(spec=SimBackend))
    outputs = {"params['velocity']": torch.empty(4, 1, 3)}
    manager.bind_step_buffers({"native": outputs})
    manager.apply_step(_context(), sim_states={})
    torch.testing.assert_close(outputs["params['velocity']"], torch.full((4, 1, 3), 7.0))


def _parameter_event(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    outputs: Mapping[str, torch.Tensor],
) -> None:
    outputs["velocity"].fill_(5.0)


@configclass(kw_only=True)
class _ParameterEventCfg(EventCfg):
    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            _parameter_event,
            {"velocity": BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))},
        )


def test_custom_event_parameter_tree_supplies_write_plan_and_bindings() -> None:
    build = BuildContext(EnvCfg(), actions={}, commands={}, num_envs=4, seed=0)
    manager = EventManager({"native": _ParameterEventCfg(mode="step")}, build)
    assert manager.step_write_declarations() == {
        "native": {"args[0]['velocity']": BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))}
    }
    manager.bind_calls({}, {}, sim=Mock(spec=SimBackend))
    outputs = {"args[0]['velocity']": torch.empty(4, 1, 3)}
    manager.bind_step_buffers({"native": outputs})
    manager.apply_step(_context(), sim_states={})
    torch.testing.assert_close(outputs["args[0]['velocity']"], torch.full((4, 1, 3), 5.0))


@pytest.mark.parametrize("mode", ["step", "interval", "episode_reset", "sim_reset"])
def test_event_dispatch_accepts_context_and_ids_only(mode: str) -> None:
    from motrix_env_core.manager.resolver import TermCall

    calls: list[torch.Tensor] = []

    def record(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        calls.append(env_ids.clone())

    build = BuildContext(EnvCfg(), actions={}, commands={}, num_envs=4, seed=0)
    term = FuncEventCfg(func=record, mode=mode, interval_range_s=(1.0, 1.0))(build)
    call = TermCall(term.dispatch, term.args, kwargs=term.kwargs)
    ids = torch.tensor([3, 1])
    call.invoke(_context(), ids)
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], ids)


def _invalid_query_annotation(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    signals: Mapping[str, float],
    output: torch.Tensor,
) -> None:
    output.zero_()


def test_nested_query_annotation_error_identifies_leaf_path() -> None:
    query = LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names="base"))
    cfg = FuncEventCfg(
        func=_invalid_query_annotation,
        params={
            "signals": {"velocity": query},
            "output": BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",))),
        },
        mode="step",
    )
    manager = EventManager(
        {"invalid": cfg},
        BuildContext(EnvCfg(), actions={}, commands={}, num_envs=4, seed=0),
    )
    with pytest.raises(TypeError, match="signals.*velocity.*Tensor"):
        manager.bind_calls({query: "velocity"}, {}, sim=Mock(spec=SimBackend))
