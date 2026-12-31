# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Interval events use compact selected-row writes without a simulator."""

from collections.abc import Callable, Mapping
from unittest.mock import Mock

import pytest
import torch
from model_fakes import identity_entity_names

from motrix_env_core.base import EnvCfg
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventManager, EventTerm, FuncEventCfg
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.mdp.events import root_velocity_kick
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.metrics import MetricsManager
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import SimModel
from motrix_env_core.sim.read import LinkLinearVelocityQuery
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import (
    AddBodyLinearVelocityWrite,
    BodyLinearVelocityWrite,
    SimWrite,
    SimWriteCompiler,
    WriteProgram,
)


class _WriteProgram(WriteProgram):
    def __init__(self, backend: "_Backend", writes: Mapping[str, SimWrite]) -> None:
        self.backend = backend
        self.declarations = dict(writes)
        self.buffers = {key: torch.full_like(backend.velocity[:, None], torch.nan) for key in writes}

    def buffer(self, name: str) -> torch.Tensor:
        return self.buffers[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        ids = torch.arange(self.backend.velocity.shape[0]) if env_ids is None else env_ids
        self.backend.writes.append(ids.clone())
        for key, value in self.buffers.items():
            if isinstance(self.declarations[key], AddBodyLinearVelocityWrite):
                self.backend.velocity[ids] += value[ids, 0]
            else:
                self.backend.velocity[ids] = value[ids, 0]


class _Backend(SimBackend):
    name = "interval-test"

    def __init__(self, num_envs: int) -> None:
        self.velocity = torch.arange(num_envs * 3, dtype=torch.float32).reshape(num_envs, 3)
        self.writes: list[torch.Tensor] = []

    @property
    def entity_map(self) -> SceneEntityMap:
        return SceneEntityMap(root_links={"robot": "base"})

    @property
    def num_dof_pos(self) -> int:
        return 0

    @property
    def num_dof_vel(self) -> int:
        return 0

    @property
    def num_actuators(self) -> int:
        return 0

    def _compile_model(self, queries) -> SimModel:
        raise NotImplementedError("The event fake does not compile scenes")

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        raise AssertionError("Interval scheduling must not step physics")

    def _compile_reads(self, queries):
        raise AssertionError("Interval events must not compile simulator reads")

    def compile_writes(
        self,
        writes: Mapping[str, SimWrite],
        *,
        reset: bool = False,
        reset_overrides: bool = True,
        forward_kinematics: bool = True,
    ) -> WriteProgram:
        assert not reset, "An interval write must not reset the simulator"
        compiler = Mock(spec=SimWriteCompiler)
        compiler.entity_map = self.entity_map
        for key, write in writes.items():
            write.compile_with(compiler, key)
            hook = (
                compiler.compile_add_body_linear_velocity
                if isinstance(write, AddBodyLinearVelocityWrite)
                else compiler.compile_body_linear_velocity
            )
            hook.assert_called_with(key, ("base",))
        return _WriteProgram(self, writes)


def _add_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    outputs: Mapping[str, torch.Tensor],
    increment: float,
) -> None:
    assert outputs["velocity"].shape == (env_ids.numel(), 1, 3)
    outputs["velocity"].fill_(increment)


def _functional_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    writes: Mapping[str, torch.Tensor],
    scale: float,
    increment: float = 2.0,
    bias: float = 1.0,
) -> None:
    writes["velocity"].copy_(ctx.env_id[env_ids, None, None] * scale + increment + bias)


@pytest.mark.parametrize("params", [{"scale": 2.0}, {"bias": 5.0, "increment": 4.0, "scale": 2.0}])
@pytest.mark.parametrize("mode", ["interval", "step", "startup"])
def test_functional_event_defaults_and_keyword_only_params_reach_backend(params: dict[str, float], mode: str) -> None:
    manager, backend, ctx = _manager(
        {
            "functional": FuncEventCfg(
                func=_functional_velocity,
                params={
                    **params,
                    "writes": {
                        "velocity": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))
                    },
                },
                mode=mode,
                interval_range_s=(1.0, 1.0),
            )
        }
    )
    initial = backend.velocity.clone()
    manager.reset(torch.tensor([3, 1]))
    if mode == "interval":
        manager.apply_interval(ctx, 0.5)
        assert backend.writes == []
        manager.apply_interval(ctx, 0.5)
        ids = torch.tensor([1, 3])
    elif mode == "startup":
        manager.apply_startup(ctx, sim_states={})
        ids = torch.arange(4)
    else:
        program, buffers = _compile_step_writes(manager, backend)
        manager.bind_step_buffers(buffers)
        manager.apply_step(ctx, sim_states={})
        program.execute()
        ids = torch.arange(4)
    expected = initial.clone()
    expected[ids] += ids[:, None] * 2.0 + params.get("increment", 2.0) + params.get("bias", 1.0)
    torch.testing.assert_close(backend.velocity, expected)
    torch.testing.assert_close(backend.writes[0], ids)


@pytest.mark.parametrize(
    "params, message",
    [
        ({}, "scale"),
        ({"scale": 2.0, "unknown": 3.0}, "unknown"),
        ({"scale": 2.0, "ctx": 3.0}, "ctx"),
        ({"scale": 2.0, "env_ids": 3.0}, "env_ids"),
        ({"scale": 2.0, "velocity": 3.0}, "velocity"),
    ],
)
def test_functional_event_rejects_invalid_binding_at_term_construction(params: dict[str, float], message: str) -> None:
    cfg = FuncEventCfg(
        func=_functional_velocity,
        params={
            "writes": {"velocity": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))},
            **params,
        },
        mode="step",
    )
    with pytest.raises(TypeError, match=message):
        cfg(_build_context(4))


def test_functional_event_rejects_callable_objects_at_term_construction() -> None:
    cfg = FuncEventCfg(
        func=torch.nn.Identity(),
        params={
            "writes": {"velocity": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))}
        },
        mode="step",
    )
    with pytest.raises(TypeError, match="Python function"):
        cfg(_build_context(4))


def test_functional_event_validates_keyword_values_at_manager_boundary() -> None:
    cfg = FuncEventCfg(
        func=_functional_velocity,
        params={
            "scale": {"not": "a static term argument"},
            "writes": {"velocity": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))},
        },
        mode="step",
    )
    with pytest.raises(TypeError, match="scale|kwargs"):
        _manager({"invalid": cfg})


@pytest.mark.parametrize("mode", ["interval", "step", "sim_reset", "startup"])
def test_event_query_arguments_require_tensor_annotation(mode: str) -> None:
    cfg = FuncEventCfg(
        func=_functional_velocity,
        params={
            "scale": LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names="base")),
            "writes": {"velocity": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))},
        },
        mode=mode,
        interval_range_s=(1.0, 1.0),
    )
    with pytest.raises(TypeError, match="Tensor"):
        _manager({"invalid": cfg})


def _scale_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    outputs: Mapping[str, torch.Tensor],
    factor: float,
) -> None:
    outputs["velocity"].fill_(factor)


@configclass(kw_only=True)
class _AddVelocityCfg(EventCfg):
    increment: float = 1.0
    dispatch: Callable = _add_velocity

    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            self.dispatch,
            {
                "velocity": (
                    BodyLinearVelocityWrite if self.dispatch is _scale_velocity else AddBodyLinearVelocityWrite
                )(selection=BodySelector(entity=None, names=("base",)))
            },
            self.increment,
        )


@pytest.mark.parametrize("mode", ["invalid", "reset"])
def test_functional_event_rejects_invalid_event_mode_at_construction(mode: str) -> None:
    with pytest.raises(ValueError, match="Event mode"):
        FuncEventCfg(func=_functional_velocity, params={"scale": 2.0}, mode=mode, interval_range_s=(1.0, 2.0))


def test_episode_reset_rejects_simulator_writes() -> None:
    with pytest.raises(ValueError, match="episode_reset"):
        _manager({"velocity": _AddVelocityCfg(mode="episode_reset")})


def _build_context(num_envs: int) -> BuildContext:

    return BuildContext(
        cfg=EnvCfg(),
        actions={},
        commands={},
        num_envs=num_envs,
        seed=7,
        model=SimModel(
            entity_map=SceneEntityMap(
                entities={"robot": identity_entity_names(joints=(), links=("base",))}, root_links={"robot": "base"}
            ),
            query_values={},
        ),
    )


def _manager(cfgs: dict[str, EventCfg], num_envs: int = 4) -> tuple[EventManager, _Backend, ManagerContext]:
    backend = _Backend(num_envs)
    manager = EventManager(cfgs, _build_context(num_envs))
    ctx = RLManagerContext(
        env_id=torch.arange(num_envs),
        actions={},
        commands={},
        metrics={},
        dt=0.125,
        sim_reset_requested=torch.zeros(num_envs, dtype=torch.bool),
        terminated=torch.zeros(num_envs, dtype=torch.bool),
        truncated=torch.zeros(num_envs, dtype=torch.bool),
        sim_failed=torch.zeros(num_envs, dtype=torch.bool),
        episode_steps=torch.zeros(num_envs, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        reward=torch.zeros(num_envs),
        rand=RandomSource(),
    )
    manager.bind_calls({}, {}, sim=backend)
    return manager, backend, ctx


def _mark_step(ctx: RLManagerContext, env_ids: torch.Tensor) -> None:
    ctx.reward[env_ids] += 1.0


def test_state_only_step_event_does_not_submit_simulator_writes() -> None:
    manager, backend, ctx = _manager({"mark": FuncEventCfg(func=_mark_step, mode="step")})
    assert manager.step_write_declarations() == {"mark": {}}
    manager.bind_step_buffers({"mark": {}})
    manager.apply_step(ctx, sim_states={})
    manager.apply_step(ctx, sim_states={})
    torch.testing.assert_close(ctx.reward, torch.full((4,), 2.0))
    assert backend.writes == []


def test_state_only_interval_event_schedules_selected_rows_without_backend_writes() -> None:
    manager, backend, ctx = _manager(
        {"mark": FuncEventCfg(func=_mark_step, mode="interval", interval_range_s=(0.25, 0.25))}
    )
    manager.reset(ctx.env_id)
    manager.apply_interval(ctx, 0.125)
    torch.testing.assert_close(ctx.reward, torch.zeros(4))
    manager.reset(torch.tensor([3, 1]))
    manager.apply_interval(ctx, 0.125)
    torch.testing.assert_close(ctx.reward, torch.tensor([1.0, 0.0, 1.0, 0.0]))
    manager.apply_interval(ctx, 0.125)
    torch.testing.assert_close(ctx.reward, torch.ones(4))
    assert backend.writes == []


@pytest.mark.parametrize("compile_reset", [False, True])
def test_state_only_reset_event_runs_for_compact_selected_rows(compile_reset: bool) -> None:
    from motrix_env_core.manager.reset import ResetManager
    from motrix_env_core.manager.resolver import ManagerProgramResolver, ManagerTermResolver

    manager, backend, ctx = _manager({"mark": FuncEventCfg(func=_mark_step, mode="sim_reset")})
    # The reset lifecycle still resets backend rows; it needs no event write buffers.
    backend.compile_writes = lambda writes, **kwargs: _WriteProgram(backend, writes)
    terms = manager.sim_reset_terms()
    resolver = ManagerProgramResolver(read_views={}, term_resolver=ManagerTermResolver())
    program = resolver.resolve_reset_program(
        context=ctx, episode_reset_calls=(), sim_reset_terms=terms, observation_terms={}
    )
    reset = ResetManager(
        terms,
        backend,
        program,
        compile=compile_reset,
        reset_metrics=MetricsManager(program.context.env_id.numel()).reset,
    )
    reset.reset_sim(torch.tensor([3, 1]), torch.tensor([True, False]))
    torch.testing.assert_close(ctx.reward, torch.tensor([0.0, 1.0, 0.0, 1.0]))


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for cross-device event regression")
@pytest.mark.parametrize("use_tensor", [False, True])
def test_velocity_kick_uses_backend_device_not_default_device(use_tensor: bool) -> None:
    # Construct config/model on CPU, while the backend owns CUDA read/write buffers.
    backend = _Backend(4)
    backend.velocity = backend.velocity.cuda()
    amplitudes = (1.0, 0.0, 0.0)
    cfg = FuncEventCfg(
        func=root_velocity_kick,
        params={
            "max_velocity": torch.tensor(amplitudes) if use_tensor else amplitudes,
            "sim_writes": {
                "velocity": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))
            },
        },
        interval_range_s=(0.125, 0.125),
    )
    with torch.device(backend.velocity.device):
        manager = EventManager({"push": cfg}, _build_context(4))
    manager.bind_calls({}, {}, sim=backend)
    _, _, ctx = _manager({})
    before = backend.velocity.clone()
    manager.reset(torch.arange(4, device="cuda"))
    manager.apply_interval(ctx, 0.125)
    assert backend.writes[0].device == backend.velocity.device
    delta = backend.velocity - before
    assert delta.device.type == "cuda"
    assert torch.all(delta[:, 0].abs() <= 1.0)
    assert torch.any(delta[:, 0] != 0.0)
    torch.testing.assert_close(delta[:, 1:], torch.zeros_like(delta[:, 1:]))


def test_event_term_owns_declarations_without_aliasing_caller_maps() -> None:
    params = {
        "outputs": {"velocity": BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))},
        "increment": 2.0,
    }
    term = EventTerm(_add_velocity, kwargs=params)
    params.clear()

    @configclass(kw_only=True)
    class OwnedEventCfg(EventCfg):
        def __call__(self, ctx: BuildContext) -> EventTerm:
            return term

    manager, backend, ctx = _manager({"owned": OwnedEventCfg(mode="step")})
    assert manager.step_write_declarations() == {
        "owned": {
            "params['outputs']['velocity']": BodyLinearVelocityWrite(
                selection=BodySelector(entity=None, names=("base",))
            )
        }
    }
    program, buffers = _compile_step_writes(manager, backend)
    manager.bind_step_buffers(buffers)
    manager.apply_step(ctx, sim_states={})
    program.execute()
    torch.testing.assert_close(backend.velocity, torch.full((4, 3), 2.0))


def _context_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    writes: Mapping[str, torch.Tensor],
    unused: float,
    velocity: torch.Tensor,
) -> None:
    writes["velocity"].copy_(velocity[env_ids, None])


def test_interval_dispatch_uses_context_supplied_for_each_call() -> None:
    query = LinkLinearVelocityQuery(selection=LinkSelector(entity=None, names="base"))
    backend = _Backend(4)
    manager = EventManager(
        {
            "context": FuncEventCfg(
                func=_context_velocity,
                params={
                    "unused": 0.0,
                    "velocity": query,
                    "writes": {
                        "velocity": BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))
                    },
                },
                interval_range_s=(1.0, 1.0),
            )
        },
        _build_context(4),
    )
    manager.bind_calls({query: "velocity"}, {}, sim=backend)
    _, _, ctx = _manager({})
    manager.reset(torch.arange(4))
    backend.velocity.zero_()
    manager.apply_interval(ctx, 1.0, sim_states={"velocity": torch.full((4, 3), 3.0)})
    torch.testing.assert_close(backend.velocity, torch.full((4, 3), 3.0))
    _, _, other = _manager({})
    backend.velocity.zero_()
    manager.apply_interval(other, 1.0, sim_states={"velocity": torch.full((4, 3), 7.0)})
    torch.testing.assert_close(backend.velocity, torch.full((4, 3), 7.0))


def test_no_due_event_does_no_io_or_random_draws() -> None:
    manager, backend, ctx = _manager({"add": _AddVelocityCfg(interval_range_s=(1.0, 2.0))})
    manager.reset(torch.arange(4))
    original = backend.velocity.clone()
    before = torch.get_rng_state().clone()
    manager.reset(torch.empty(0, dtype=torch.int64))
    for _ in range(4):
        manager.apply_interval(ctx, 0.125)
    assert backend.writes == []
    assert torch.equal(before, torch.get_rng_state())
    torch.testing.assert_close(backend.velocity, original)


def test_selected_reset_preserves_other_deadlines_and_compact_row_alignment() -> None:
    manager, backend, ctx = _manager({"add": _AddVelocityCfg(interval_range_s=(1.0, 1.0))})
    initial = backend.velocity.clone()
    manager.reset(torch.arange(4))
    manager.apply_interval(ctx, 0.5)
    manager.reset(torch.tensor([3, 1]))
    assert backend.writes == []
    manager.apply_interval(ctx, 0.5)
    torch.testing.assert_close(backend.writes[-1], torch.tensor([0, 2]))
    expected = initial.clone()
    expected[[0, 2]] += 1.0
    torch.testing.assert_close(backend.velocity, expected)
    # Backend increments must add to a fresh external simulator mutation.
    backend.velocity[[1, 3]] += 20.0
    expected[[1, 3]] += 21.0
    manager.apply_interval(ctx, 0.5)
    torch.testing.assert_close(backend.velocity, expected)


def test_overlapping_events_run_in_declaration_order() -> None:
    manager, backend, ctx = _manager(
        {
            "first": _AddVelocityCfg(interval_range_s=(1.0, 1.0), increment=2.0),
            "second": _AddVelocityCfg(interval_range_s=(1.0, 1.0), increment=5.0, dispatch=_scale_velocity),
        }
    )
    initial = backend.velocity.clone()
    manager.reset(torch.tensor([3, 1]))
    manager.apply_interval(ctx, 1.0)
    expected = initial.clone()
    expected[[1, 3]] = 5.0
    torch.testing.assert_close(backend.velocity, expected)
    assert len(backend.writes) == 2
    for ids in backend.writes:
        torch.testing.assert_close(ids, torch.tensor([1, 3]))


def test_late_event_fires_once_and_reschedules_from_current_clock() -> None:
    manager, backend, ctx = _manager({"add": _AddVelocityCfg(interval_range_s=(1.0, 1.0))})
    initial = backend.velocity.clone()
    manager.reset(torch.arange(4))
    manager.apply_interval(ctx, 3.5)
    torch.testing.assert_close(backend.velocity, initial + 1.0)
    assert len(backend.writes) == 1
    before = torch.get_rng_state().clone()
    manager.apply_interval(ctx, 0.5)
    assert len(backend.writes) == 1
    assert torch.equal(before, torch.get_rng_state())
    manager.apply_interval(ctx, 0.5)
    torch.testing.assert_close(backend.velocity, initial + 2.0)


def test_repeated_control_dt_fires_at_interval_boundary() -> None:
    manager, backend, ctx = _manager({"add": _AddVelocityCfg(interval_range_s=(5.0, 5.0))})
    manager.reset(torch.arange(4))
    for _ in range(249):
        manager.apply_interval(ctx, 0.02)
    assert backend.writes == []
    manager.apply_interval(ctx, 0.02)
    assert len(backend.writes) == 1


def test_seeded_mixed_deadlines_and_kicks_are_reproducible() -> None:
    def rollout(
        max_velocity: tuple[float, float, float] | torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        torch.manual_seed(23)
        manager, backend, ctx = _manager(
            {
                "kick": FuncEventCfg(
                    func=root_velocity_kick,
                    params={
                        "max_velocity": max_velocity,
                        "sim_writes": {
                            "velocity": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))
                        },
                    },
                    interval_range_s=(1.0, 2.0),
                )
            },
            num_envs=32,
        )
        manager.reset(torch.arange(32))
        manager.apply_interval(ctx, 1.5)
        assert 0 < backend.writes[0].numel() < 32
        manager.apply_interval(ctx, 0.75)
        manager.reset(torch.tensor([2, 7]))
        manager.apply_interval(ctx, 1.25)
        return backend.writes, backend.velocity.clone(), torch.get_rng_state().clone()

    amplitudes = (0.5, 0.75, 0.25)
    ids, velocity, state = rollout(amplitudes)
    repeated_ids, repeated_velocity, repeated_state = rollout(torch.tensor(amplitudes))
    assert len(ids) == len(repeated_ids)
    for actual, repeated in zip(ids, repeated_ids, strict=True):
        torch.testing.assert_close(actual, repeated)
    torch.testing.assert_close(velocity, repeated_velocity, rtol=0, atol=0)
    assert torch.equal(state, repeated_state)


@pytest.mark.parametrize("amplitudes", [(0.5, 0.75, 0.0), (0.0, 0.0, 0.25), (0.0, 0.0, 0.0)])
def test_root_kick_adds_bounded_xyz_delta_and_preserves_disabled_axes(amplitudes: tuple[float, float, float]) -> None:
    torch.manual_seed(19)
    manager, backend, ctx = _manager(
        {
            "kick": FuncEventCfg(
                func=root_velocity_kick,
                params={
                    "max_velocity": amplitudes,
                    "sim_writes": {
                        "velocity": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))
                    },
                },
                interval_range_s=(1.0, 1.0),
            )
        }
    )
    initial = backend.velocity.clone()
    manager.reset(torch.tensor([3, 1]))
    manager.apply_interval(ctx, 1.0)
    torch.testing.assert_close(backend.velocity[[0, 2]], initial[[0, 2]], rtol=0, atol=0)
    delta = backend.velocity[[1, 3]] - initial[[1, 3]]
    bounds = torch.tensor(amplitudes)
    assert bool((delta.abs() <= bounds + 1e-6).all())
    for axis, amplitude in enumerate(amplitudes):
        if amplitude == 0.0:
            torch.testing.assert_close(backend.velocity[:, axis], initial[:, axis], rtol=0, atol=0)
        else:
            assert bool((delta[:, axis] != 0.0).all())


@pytest.mark.parametrize("interval", [(0.0, 1.0), (-1.0, 1.0), (2.0, 1.0), (1.0, float("inf")), (float("nan"), 2.0)])
def test_invalid_intervals_are_rejected(interval: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="interval_range_s"):
        cfg = _AddVelocityCfg(interval_range_s=interval)
        _manager({"invalid": cfg})


def test_mutated_invalid_interval_is_rejected_at_manager_boundary() -> None:
    cfg = _AddVelocityCfg(interval_range_s=(1.0, 2.0))
    cfg.interval_range_s = (0.0, 1.0)
    with pytest.raises(ValueError, match="interval_range_s"):
        _manager({"invalid": cfg})


def _missing_writes(ctx: ManagerContext, env_ids: torch.Tensor, increment: float) -> None:
    pass


def _untyped(ctx, env_ids, outputs, increment) -> None:
    pass


@pytest.mark.parametrize("dispatch", [_missing_writes, _untyped])
def test_invalid_event_dispatch_signatures_are_rejected(dispatch: Callable) -> None:
    with pytest.raises(TypeError, match="dispatch|annotate"):
        _manager({"invalid": _AddVelocityCfg(interval_range_s=(1.0, 1.0), dispatch=dispatch)})


def _compile_step_writes(
    manager: EventManager, backend: _Backend
) -> tuple[WriteProgram, dict[str, dict[str, torch.Tensor]]]:
    """Compile one merged program and collect its step-event buffers, as the env does."""
    declarations: dict[str, SimWrite] = {}
    for writes in manager.step_write_declarations().values():
        declarations.update(writes)
    program = backend.compile_writes(declarations, reset=False)
    buffers = {
        event_name: {key: program.buffer(key) for key in writes}
        for event_name, writes in manager.step_write_declarations().items()
    }
    return program, buffers


def test_reset_event_has_no_interval_program_or_step_execution() -> None:
    term = EventTerm(
        _add_velocity,
        {"velocity": BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("base",)))},
        2.0,
        mode="sim_reset",
    )
    assert term.mode == "sim_reset"
    manager, backend, ctx = _manager({"reset_velocity": _AddVelocityCfg(mode="sim_reset")})
    initial = backend.velocity.clone()
    before = torch.get_rng_state().clone()
    manager.reset(torch.tensor([3, 1]))
    manager.bind_step_buffers({})
    for _ in range(3):
        manager.apply_step(ctx, sim_states={})
        manager.apply_interval(ctx, 1.0)
    assert backend.writes == []
    assert manager.step_write_declarations() == {}
    torch.testing.assert_close(backend.velocity, initial)
    assert torch.equal(before, torch.get_rng_state())


def test_step_event_fires_full_batch_every_call_without_random_draws() -> None:
    manager, backend, ctx = _manager({"add": _AddVelocityCfg(mode="step")})
    program, buffers = _compile_step_writes(manager, backend)
    manager.bind_step_buffers(buffers)
    initial = backend.velocity.clone()
    before = torch.get_rng_state().clone()
    for step in range(3):
        manager.apply_step(ctx, sim_states={})
        program.execute()
        assert len(backend.writes) == step + 1
        for ids in backend.writes:
            torch.testing.assert_close(ids, torch.arange(4))
    expected = initial + 3.0
    torch.testing.assert_close(backend.velocity, expected)
    assert torch.equal(before, torch.get_rng_state())


def test_step_event_reset_does_not_fire_or_consume_randomness() -> None:
    manager, backend, ctx = _manager({"add": _AddVelocityCfg(mode="step")})
    _compile_step_writes(manager, backend)
    initial = backend.velocity.clone()
    before = torch.get_rng_state().clone()
    manager.reset(torch.tensor([1, 3]))
    assert backend.writes == []
    torch.testing.assert_close(backend.velocity, initial)
    assert torch.equal(before, torch.get_rng_state())


def test_interval_mode_requires_interval_range_s() -> None:
    with pytest.raises(ValueError, match="interval_range_s"):
        _manager({"invalid": _AddVelocityCfg()})


@pytest.mark.parametrize("mode", ["periodic", ""])
def test_invalid_event_mode_is_rejected(mode: str) -> None:
    with pytest.raises(ValueError, match="mode"):
        _manager({"invalid": _AddVelocityCfg(mode=mode)})


def test_mutated_invalid_mode_is_rejected_at_manager_boundary() -> None:
    cfg = _AddVelocityCfg(mode="step")
    cfg.mode = "periodic"
    with pytest.raises(ValueError, match="mode"):
        _manager({"invalid": cfg})
