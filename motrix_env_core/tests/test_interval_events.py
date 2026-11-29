# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Interval events use selected fresh reads and compact writes without a simulator."""

from collections.abc import Callable, Mapping

import pytest
import torch

from motrix_env_core.base import EnvCfg
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventManager, EventTerm
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.mdp.events import RootVelocityKickCfg
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.model import BodyModel, SimModel, SimModelCompiler
from motrix_env_core.sim.read import LinkLinearVelocityQuery, PhysicsReadProgram, SimDataQuery
from motrix_env_core.sim.write import BodyLinearVelocityWrite, SimWrite, WriteProgram


class _ReadProgram(PhysicsReadProgram):
    def __init__(self, backend: "_Backend", queries: Mapping[str, SimDataQuery]) -> None:
        self.backend = backend
        self.queries = dict(queries)
        self.views = {key: torch.full_like(backend.velocity, torch.nan) for key in queries}

    @property
    def arena_bytes(self) -> int:
        return sum(value.numel() * value.element_size() for value in self.views.values())

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self.views)

    def query(self, key: str) -> SimDataQuery:
        return self.queries[key]

    def view(self, key: str) -> torch.Tensor:
        return self.views[key]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        assert env_ids is not None, "Events must refresh only due rows"
        self.backend.reads.append(env_ids.clone())
        for value in self.views.values():
            value[env_ids] = self.backend.velocity[env_ids]


class _WriteProgram(WriteProgram):
    def __init__(self, backend: "_Backend", writes: Mapping[str, SimWrite]) -> None:
        self.backend = backend
        self.buffers = {key: torch.full_like(backend.velocity[:, None], torch.nan) for key in writes}

    def buffer(self, name: str) -> torch.Tensor:
        return self.buffers[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        assert env_ids is not None, "Events must write only due rows"
        self.backend.writes.append(env_ids.clone())
        for value in self.buffers.values():
            self.backend.velocity[env_ids] = value[env_ids, 0]


class _Backend(SimBackend):
    name = "interval-test"

    def __init__(self, num_envs: int) -> None:
        self.velocity = torch.arange(num_envs * 3, dtype=torch.float32).reshape(num_envs, 3)
        self.reads: list[torch.Tensor] = []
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

    def compile_reads(self, queries: Mapping[str, SimDataQuery]) -> PhysicsReadProgram:
        assert all(isinstance(query, LinkLinearVelocityQuery) and query.link == "base" for query in queries.values())
        return _ReadProgram(self, queries)

    def compile_writes(
        self, writes: Mapping[str, SimWrite], *, reset: bool = False, forward_kinematics: bool = True
    ) -> WriteProgram:
        assert not reset, "An interval write must not reset the simulator"
        assert all(
            isinstance(write, BodyLinearVelocityWrite) and write.bodies == ("base",) for write in writes.values()
        )
        return _WriteProgram(self, writes)


def _add_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_reads: Mapping[str, torch.Tensor],
    sim_writes: Mapping[str, torch.Tensor],
    increment: float,
) -> None:
    assert sim_reads["velocity"].shape == (ctx.env_id.numel(), 3)
    assert sim_writes["velocity"].shape == (env_ids.numel(), 1, 3)
    assert sim_reads["velocity"].data_ptr() != sim_writes["velocity"].data_ptr()
    sim_writes["velocity"].copy_((sim_reads["velocity"][env_ids] + increment).unsqueeze(1))


def _scale_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    sim_reads: Mapping[str, torch.Tensor],
    sim_writes: Mapping[str, torch.Tensor],
    factor: float,
) -> None:
    sim_writes["velocity"].copy_((sim_reads["velocity"][env_ids] * factor).unsqueeze(1))


@configclass(kw_only=True)
class _AddVelocityCfg(EventCfg):
    increment: float = 1.0
    dispatch: Callable = _add_velocity

    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            self.dispatch,
            self.increment,
            reads={"velocity": LinkLinearVelocityQuery(link="base")},
            writes={"velocity": BodyLinearVelocityWrite(bodies=("base",))},
        )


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


def _manager(cfgs: dict[str, EventCfg], num_envs: int = 4) -> tuple[EventManager, _Backend]:
    backend = _Backend(num_envs)
    manager = EventManager(cfgs, _build_context(num_envs), backend)
    manager.bind_context(
        ManagerContext(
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
    )
    return manager, backend


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for cross-device event regression")
def test_velocity_kick_uses_backend_device_not_default_device() -> None:
    # Construct config/model on CPU, while the backend owns CUDA read/write buffers.
    backend = _Backend(4)
    backend.velocity = backend.velocity.cuda()
    cfg = RootVelocityKickCfg(interval_range_s=(0.125, 0.125), max_velocity=(1.0, 0.0, 0.0))
    manager = EventManager({"push": cfg}, _build_context(4), backend)
    source, _ = _manager({})
    manager.bind_context(source._context)
    before = backend.velocity.clone()
    manager.reset(torch.arange(4, device="cuda"))
    manager.apply_interval(0.125)
    delta = backend.velocity - before
    assert delta.device.type == "cuda"
    assert torch.all(delta[:, 0].abs() <= 1.0)
    assert torch.any(delta[:, 0] != 0.0)
    torch.testing.assert_close(delta[:, 1:], torch.zeros_like(delta[:, 1:]))


def test_no_due_event_does_no_io_or_random_draws() -> None:
    manager, backend = _manager({"add": _AddVelocityCfg(interval_range_s=(1.0, 2.0))})
    manager.reset(torch.arange(4))
    original = backend.velocity.clone()
    before = torch.get_rng_state().clone()
    manager.reset(torch.empty(0, dtype=torch.int64))
    for _ in range(4):
        manager.apply_interval(0.125)
    assert backend.reads == [] and backend.writes == []
    assert torch.equal(before, torch.get_rng_state())
    torch.testing.assert_close(backend.velocity, original)


def test_selected_reset_preserves_other_deadlines_and_compact_row_alignment() -> None:
    manager, backend = _manager({"add": _AddVelocityCfg(interval_range_s=(1.0, 1.0))})
    initial = backend.velocity.clone()
    manager.reset(torch.arange(4))
    manager.apply_interval(0.5)
    manager.reset(torch.tensor([3, 1]))
    assert backend.reads == [] and backend.writes == []
    manager.apply_interval(0.5)
    torch.testing.assert_close(backend.reads[-1], torch.tensor([0, 2]))
    torch.testing.assert_close(backend.writes[-1], torch.tensor([0, 2]))
    expected = initial.clone()
    expected[[0, 2]] += 1.0
    torch.testing.assert_close(backend.velocity, expected)
    # A fresh simulator mutation must win over both ctx.sim and an older read arena.
    backend.velocity[[1, 3]] += 20.0
    expected[[1, 3]] += 21.0
    manager.apply_interval(0.5)
    torch.testing.assert_close(backend.reads[-1], torch.tensor([1, 3]))
    torch.testing.assert_close(backend.velocity, expected)


def test_overlapping_events_run_in_order_and_reread_previous_writes() -> None:
    manager, backend = _manager(
        {
            "first": _AddVelocityCfg(interval_range_s=(1.0, 1.0), increment=2.0),
            "second": _AddVelocityCfg(interval_range_s=(1.0, 1.0), increment=5.0, dispatch=_scale_velocity),
        }
    )
    initial = backend.velocity.clone()
    manager.reset(torch.tensor([3, 1]))
    manager.apply_interval(1.0)
    expected = initial.clone()
    expected[[1, 3]] = (initial[[1, 3]] + 2.0) * 5.0
    torch.testing.assert_close(backend.velocity, expected)
    assert len(backend.reads) == len(backend.writes) == 2
    for ids in backend.reads + backend.writes:
        torch.testing.assert_close(ids, torch.tensor([1, 3]))


def test_late_event_fires_once_and_reschedules_from_current_clock() -> None:
    manager, backend = _manager({"add": _AddVelocityCfg(interval_range_s=(1.0, 1.0))})
    initial = backend.velocity.clone()
    manager.reset(torch.arange(4))
    manager.apply_interval(3.5)
    torch.testing.assert_close(backend.velocity, initial + 1.0)
    assert len(backend.writes) == 1
    before = torch.get_rng_state().clone()
    manager.apply_interval(0.5)
    assert len(backend.writes) == 1
    assert torch.equal(before, torch.get_rng_state())
    manager.apply_interval(0.5)
    torch.testing.assert_close(backend.velocity, initial + 2.0)


def test_repeated_control_dt_fires_at_interval_boundary() -> None:
    manager, backend = _manager({"add": _AddVelocityCfg(interval_range_s=(5.0, 5.0))})
    manager.reset(torch.arange(4))
    for _ in range(249):
        manager.apply_interval(0.02)
    assert backend.writes == []
    manager.apply_interval(0.02)
    assert len(backend.writes) == 1


def test_seeded_mixed_deadlines_and_kicks_are_reproducible() -> None:
    def rollout() -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        torch.manual_seed(23)
        manager, backend = _manager(
            {
                "kick": RootVelocityKickCfg(
                    interval_range_s=(1.0, 2.0),
                    max_velocity=(0.5, 0.75, 0.25),
                )
            },
            num_envs=32,
        )
        manager.reset(torch.arange(32))
        manager.apply_interval(1.5)
        assert 0 < backend.writes[0].numel() < 32
        manager.apply_interval(0.75)
        manager.reset(torch.tensor([2, 7]))
        manager.apply_interval(1.25)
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
    manager, backend = _manager(
        {
            "kick": RootVelocityKickCfg(
                interval_range_s=(1.0, 1.0),
                max_velocity=amplitudes,
            )
        }
    )
    initial = backend.velocity.clone()
    manager.reset(torch.tensor([3, 1]))
    manager.apply_interval(1.0)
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


def _missing_reads(
    ctx: ManagerContext, env_ids: torch.Tensor, sim_writes: Mapping[str, torch.Tensor], increment: float
) -> None:
    pass


def _untyped(ctx, env_ids, sim_reads, sim_writes, increment) -> None:
    pass


@pytest.mark.parametrize("dispatch", [_missing_reads, _untyped])
def test_invalid_event_dispatch_signatures_are_rejected(dispatch: Callable) -> None:
    with pytest.raises(TypeError, match="dispatch|annotate"):
        _manager({"invalid": _AddVelocityCfg(interval_range_s=(1.0, 1.0), dispatch=dispatch)})
