# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Interval events use compact selected-row writes without a simulator."""

from collections.abc import Callable, Mapping

import pytest
import torch
from omegaconf import OmegaConf

from motrix_env_core.base import EnvCfg
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventManager, EventTerm, FuncEventCfg
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.mdp.events import RootVelocityKickCfg
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.model import BodyModel, SimModel, SimModelCompiler
from motrix_env_core.sim.read import LinkLinearVelocityQuery
from motrix_env_core.sim.write import AddBodyLinearVelocityWrite, BodyLinearVelocityWrite, SimWrite, WriteProgram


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
    def num_dof_pos(self) -> int:
        return 0

    @property
    def num_dof_vel(self) -> int:
        return 0

    @property
    def num_actuators(self) -> int:
        return 0

    @property
    def model_compiler(self) -> SimModelCompiler:
        raise NotImplementedError("The event fake does not compile scenes")

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        raise AssertionError("Interval scheduling must not step physics")

    def _compile_reads(self, queries):
        raise AssertionError("Interval events must not compile simulator reads")

    def compile_writes(
        self, writes: Mapping[str, SimWrite], *, reset: bool = False, forward_kinematics: bool = True
    ) -> WriteProgram:
        assert not reset, "An interval write must not reset the simulator"
        assert all(
            isinstance(write, (BodyLinearVelocityWrite, AddBodyLinearVelocityWrite)) and write.bodies == ("base",)
            for write in writes.values()
        )
        return _WriteProgram(self, writes)


def _add_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    increment: float,
) -> None:
    assert sim_writes["velocity"].shape == (env_ids.numel(), 1, 3)
    sim_writes["velocity"].fill_(increment)


def _functional_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    scale: float,
    increment: float = 2.0,
    *,
    bias: float = 1.0,
) -> None:
    sim_writes["velocity"].copy_(ctx.env_id[env_ids, None, None] * scale + increment + bias)


@pytest.mark.parametrize("params", [{"scale": 2.0}, {"bias": 5.0, "increment": 4.0, "scale": 2.0}])
@pytest.mark.parametrize("mode", ["interval", "step"])
def test_functional_event_defaults_and_keyword_only_params_reach_backend(params: dict[str, float], mode: str) -> None:
    manager, backend, ctx = _manager(
        {
            "functional": FuncEventCfg(
                func=_functional_velocity,
                params=params,
                sim_writes={"velocity": AddBodyLinearVelocityWrite(bodies=("base",))},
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
    else:
        program, buffers = _compile_step_writes(manager, backend)
        manager.apply_step(ctx, buffers)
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
        ({"scale": 2.0, "sim_writes": 3.0}, "sim_writes"),
    ],
)
def test_functional_event_rejects_invalid_binding_at_term_construction(params: dict[str, float], message: str) -> None:
    cfg = FuncEventCfg(
        func=_functional_velocity,
        params=params,
        sim_writes={"velocity": AddBodyLinearVelocityWrite(bodies=("base",))},
        mode="step",
    )
    with pytest.raises(TypeError, match=message):
        cfg(_build_context(4))


def test_functional_event_rejects_callable_objects_at_term_construction() -> None:
    cfg = FuncEventCfg(
        func=torch.nn.Identity(),
        params={},
        sim_writes={"velocity": AddBodyLinearVelocityWrite(bodies=("base",))},
        mode="step",
    )
    with pytest.raises(TypeError, match="Python function"):
        cfg(_build_context(4))


def test_functional_event_validates_keyword_values_at_manager_boundary() -> None:
    cfg = FuncEventCfg(
        func=_functional_velocity,
        params={"scale": {"not": "a static term argument"}},
        sim_writes={"velocity": AddBodyLinearVelocityWrite(bodies=("base",))},
        mode="step",
    )
    with pytest.raises(TypeError, match="scale|kwargs"):
        _manager({"invalid": cfg})


@pytest.mark.parametrize("mode", ["interval", "step", "reset"])
def test_functional_event_rejects_data_query_params_at_manager_boundary(mode: str) -> None:
    cfg = FuncEventCfg(
        func=_functional_velocity,
        params={"scale": LinkLinearVelocityQuery(link="base")},
        sim_writes={"velocity": AddBodyLinearVelocityWrite(bodies=("base",))},
        mode=mode,
        interval_range_s=(1.0, 1.0),
    )
    with pytest.raises(TypeError, match=r"data query.*ctx\.sim"):
        _manager({"invalid": cfg})


def _scale_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    factor: float,
) -> None:
    sim_writes["velocity"].fill_(factor)


@configclass(kw_only=True)
class _AddVelocityCfg(EventCfg):
    increment: float = 1.0
    dispatch: Callable = _add_velocity

    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            self.dispatch,
            self.increment,
            sim_writes={
                "velocity": (
                    BodyLinearVelocityWrite if self.dispatch is _scale_velocity else AddBodyLinearVelocityWrite
                )(bodies=("base",))
            },
        )


@pytest.mark.parametrize("mode", ["interval", "step", "reset"])
def test_event_config_structured_round_trip_preserves_validation(mode: str) -> None:
    original = RootVelocityKickCfg(mode=mode, interval_range_s=(1.0, 2.0))
    structured = OmegaConf.structured(original)
    restored = OmegaConf.to_object(structured)
    assert isinstance(restored, RootVelocityKickCfg)
    assert restored.mode == mode
    assert tuple(restored.interval_range_s) == original.interval_range_s

    structured.mode = "invalid"
    with pytest.raises(ValueError, match="Event mode"):
        OmegaConf.to_object(structured)


def _build_context(num_envs: int) -> BuildContext:
    root = BodyModel(
        name="robot",
        base_link_name="base",
        link_names=("base",),
        joint_names=(),
        joint_pos_limits=None,
        actuators=(),
        init_base_position=torch.zeros(3),
        init_base_quat=torch.tensor([0.0, 0.0, 0.0, 1.0]),
        init_joint_pos=torch.empty(0),
        init_link_positions=torch.zeros(1, 3),
        init_link_quats=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
    )
    return BuildContext(
        cfg=EnvCfg(),
        actions={},
        commands={},
        num_envs=num_envs,
        seed=7,
        model=SimModel(actuators=(), init_dof_pos=torch.empty(0), bodies={"robot": root}),
    )


def _manager(cfgs: dict[str, EventCfg], num_envs: int = 4) -> tuple[EventManager, _Backend, ManagerContext]:
    backend = _Backend(num_envs)
    manager = EventManager(cfgs, _build_context(num_envs), backend)
    ctx = ManagerContext(
        env_id=torch.arange(num_envs),
        actions={},
        commands={},
        metrics={},
        sim={"velocity": torch.full_like(backend.velocity, -1000.0)},
        dt=0.125,
        sim_reset_requested=torch.zeros(num_envs, dtype=torch.bool),
        terminated=torch.zeros(num_envs, dtype=torch.bool),
        reward=torch.zeros(num_envs),
        rand=RandomSource(),
    )
    return manager, backend, ctx


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for cross-device event regression")
def test_velocity_kick_uses_backend_device_not_default_device() -> None:
    # Construct config/model on CPU, while the backend owns CUDA read/write buffers.
    backend = _Backend(4)
    backend.velocity = backend.velocity.cuda()
    cfg = RootVelocityKickCfg(interval_range_s=(0.125, 0.125), max_velocity=(1.0, 0.0, 0.0))
    manager = EventManager({"push": cfg}, _build_context(4), backend)
    _, _, ctx = _manager({})
    before = backend.velocity.clone()
    manager.reset(torch.arange(4, device="cuda"))
    manager.apply_interval(ctx, 0.125)
    delta = backend.velocity - before
    assert delta.device.type == "cuda"
    assert torch.all(delta[:, 0].abs() <= 1.0)
    assert torch.any(delta[:, 0] != 0.0)
    torch.testing.assert_close(delta[:, 1:], torch.zeros_like(delta[:, 1:]))


def test_event_term_owns_declarations_without_aliasing_caller_maps() -> None:
    writes = {"velocity": BodyLinearVelocityWrite(bodies=("base",))}
    term = EventTerm(_add_velocity, 2.0, sim_writes=writes)
    writes.clear()
    assert term.sim_writes == {"velocity": BodyLinearVelocityWrite(bodies=("base",))}
    assert term.args == (2.0,)


def _context_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_writes: Mapping[str, torch.Tensor],
    unused: float,
) -> None:
    sim_writes["velocity"].copy_(ctx.sim["velocity"][env_ids, None])


def test_interval_dispatch_uses_context_supplied_for_each_call() -> None:
    manager, backend, ctx = _manager(
        {"context": _AddVelocityCfg(interval_range_s=(1.0, 1.0), dispatch=_context_velocity)}
    )
    manager.reset(torch.arange(4))
    backend.velocity.zero_()
    ctx.sim["velocity"].fill_(3.0)
    manager.apply_interval(ctx, 1.0)
    torch.testing.assert_close(backend.velocity, torch.full((4, 3), 3.0))
    _, _, other = _manager({})
    backend.velocity.zero_()
    other.sim["velocity"].fill_(7.0)
    manager.apply_interval(other, 1.0)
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
    def rollout() -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        torch.manual_seed(23)
        manager, backend, ctx = _manager(
            {
                "kick": RootVelocityKickCfg(
                    interval_range_s=(1.0, 2.0),
                    max_velocity=(0.5, 0.75, 0.25),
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

    ids, velocity, state = rollout()
    repeated_ids, repeated_velocity, repeated_state = rollout()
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
            "kick": RootVelocityKickCfg(
                interval_range_s=(1.0, 1.0),
                max_velocity=amplitudes,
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


def _untyped(ctx, env_ids, sim_writes, increment) -> None:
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
        2.0,
        sim_writes={"velocity": BodyLinearVelocityWrite(bodies=("base",))},
        mode="reset",
    )
    assert term.mode == "reset"
    manager, backend, ctx = _manager({"reset_velocity": _AddVelocityCfg(mode="reset")})
    initial = backend.velocity.clone()
    before = torch.get_rng_state().clone()
    manager.reset(torch.tensor([3, 1]))
    for _ in range(3):
        manager.apply_step(ctx, {})
        manager.apply_interval(ctx, 1.0)
    assert backend.writes == []
    assert manager.step_write_declarations() == {}
    torch.testing.assert_close(backend.velocity, initial)
    assert torch.equal(before, torch.get_rng_state())


def test_step_event_fires_full_batch_every_call_without_random_draws() -> None:
    manager, backend, ctx = _manager({"add": _AddVelocityCfg(mode="step")})
    program, buffers = _compile_step_writes(manager, backend)
    initial = backend.velocity.clone()
    before = torch.get_rng_state().clone()
    for step in range(3):
        manager.apply_step(ctx, buffers)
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


def test_step_events_fire_before_interval_events() -> None:
    # Step events run in the apply_action stage; interval events run later, at
    # the pre-physics boundary, regardless of interleaved declaration order.
    manager, backend, ctx = _manager(
        {
            "step": _AddVelocityCfg(mode="step", increment=2.0, dispatch=_scale_velocity),
            "interval": _AddVelocityCfg(interval_range_s=(1.0, 1.0)),
        }
    )
    program, buffers = _compile_step_writes(manager, backend)
    manager.reset(torch.arange(4))
    manager.apply_step(ctx, buffers)
    program.execute()
    manager.apply_interval(ctx, 1.0)
    # The step event replaces every row with 2.0, then the due interval event adds 1.0.
    torch.testing.assert_close(backend.velocity, torch.full((4, 3), 3.0))
    assert [ids.tolist() for ids in backend.writes] == [[0, 1, 2, 3], [0, 1, 2, 3]]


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
