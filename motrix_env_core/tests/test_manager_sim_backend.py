# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Fake-backend tests for the manager SimBackend boundary (issue #222)."""

import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.control import ControlLoop
from motrix_env_core.controller import PolicyController
from motrix_env_core.manager.actions import (
    ActionCfg,
    ActionTerm,
    ManagerActionsCfg,
)
from motrix_env_core.manager.commands import CommandCfg, CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.env import ManagerBasedEnv
from motrix_env_core.manager.events import (
    EventCfg,
    EventResetMode,
    EventRuntime,
    EventTerm,
    FuncEventCfg,
    ManagerEventsCfg,
)
from motrix_env_core.manager.metrics import metric
from motrix_env_core.manager.observations import (
    FuncObservationCfg,
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ObservationRuntime,
    ObservationTermCfg,
    ObsTerm,
    UniformNoiseCfg,
)
from motrix_env_core.manager.shared import SharedDataCfg
from motrix_env_core.observations import EnvObs
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.metrics import FuncMetricCfg
from motrix_env_core.rl.manager.rewards import (
    FuncRewardCfg,
    ManagerRewardsCfg,
    RewardRuntime,
    RewardTerm,
    RewardTermCfg,
)
from motrix_env_core.rl.manager.terminations import (
    FuncTerminationCfg,
    ManagerTerminationsCfg,
    TerminationTerm,
    TerminationTermCfg,
)
from motrix_env_core.sim import (
    BodyJointPositionQuery,
    ModelQuery,
    ReadProgram,
)
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import ActuatorKpQuery, SimModel, SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.registry import register_sim_backend
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import (
    CtrlTargetsWrite,
    JointPositionWrite,
    JointVelocityWrite,
    LinkExternalWrenchWrite,
    SimWrite,
    SimWriteCompiler,
    WriteProgram,
)

_ACTUATORS = ("unrouted", "routed")


def _core_model() -> SimModel:
    """The required core layout every backend must compile for ManagerBasedRLEnv."""
    return SimModel(
        entity_map=SceneEntityMap(
            entities={
                "robot": EntityNames(
                    joints={name: name for name in ("left", "right")}, actuators={name: name for name in _ACTUATORS}
                )
            },
            root_links={"robot": "robot"},
            actuator_names=_ACTUATORS,
        ),
        query_values={},
    )


class _FakeWriteProgram(WriteProgram):
    def __init__(self, backend: "_FakeBackend", writes, reset: bool) -> None:
        self._backend = backend
        self._reset = reset
        all_names = _ACTUATORS
        self._routes = {}
        self._buffers = {}
        self._joint_position_writes = set()
        self._velocity_routes = {}
        self._wrench_routes = set()
        for name, write in writes.items():
            if isinstance(write, CtrlTargetsWrite):
                compiler = Mock(spec=SimWriteCompiler)
                compiler.entity_map = backend.entity_map
                write.compile_with(compiler, name)
                targets = compiler.compile_ctrl_targets.call_args.args[1]
                route = (
                    tuple(range(len(all_names)))
                    if targets is None
                    else tuple(all_names.index(target) for target in targets)
                )
                self._routes[name] = route
                self._buffers[name] = torch.zeros((backend.num_envs, len(route)), dtype=torch.float32)
            elif isinstance(write, JointVelocityWrite):
                compiler = Mock(spec=SimWriteCompiler)
                compiler.entity_map = backend.entity_map
                write.compile_with(compiler, name)
                targets = compiler.compile_joint_velocity.call_args.args[1]
                route = tuple(("left", "right").index(target) for target in targets)
                self._velocity_routes[name] = route
                self._buffers[name] = torch.zeros((backend.num_envs, len(route)), dtype=torch.float32)
            elif isinstance(write, LinkExternalWrenchWrite):
                self._wrench_routes.add(name)
                self._buffers[name] = torch.zeros_like(backend.wrench)
            elif isinstance(write, JointPositionWrite):
                self._joint_position_writes.add(name)
                self._buffers[name] = torch.zeros_like(backend.dof_pos)

    def buffer(self, name: str) -> torch.Tensor:
        return self._buffers[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        ids = torch.arange(self._backend.num_envs, dtype=torch.int64) if env_ids is None else env_ids
        if self._reset:
            self._backend.dof_pos[ids] = torch.tensor([0.5, -0.5], dtype=torch.float32)
            self._backend.dof_vel[ids] = 0.0
            self._backend.wrench[ids] = 0.0
        for name in self._wrench_routes:
            self._backend.wrench[ids] = self.buffer(name)[ids]
        for name, buffer in self._buffers.items():
            if name in self._joint_position_writes or (self._reset and name.endswith("_position")):
                self._backend.dof_pos[ids] = buffer[ids]
            elif self._reset and name.endswith("_velocity"):
                self._backend.dof_vel[ids] = buffer[ids]
        if self._reset:
            self._backend.reset_calls.append((ids.clone(), self._backend.dof_pos[ids].clone()))
            self._backend.ctrl_targets[ids] = 0.0
        for name, route in self._velocity_routes.items():
            route_index = torch.tensor(route, dtype=torch.int64)
            self._backend.dof_vel[ids[:, None], route_index] = self.buffer(name)[ids]
        for name, route in self._routes.items():
            route_index = torch.tensor(route, dtype=torch.int64)
            self._backend.ctrl_targets[ids[:, None], route_index] = self.buffer(name)[ids]
        if self._routes:
            self._backend.ctrl_write_count += 1
        if self._buffers and not self._reset:
            self._backend.write_count += 1


class _FakeWriteCompiler:
    def __init__(self, backend: "_FakeBackend") -> None:
        self._backend = backend

    def compile(self, writes, *, reset: bool = False, forward_kinematics: bool = True) -> WriteProgram:
        del forward_kinematics
        return _FakeWriteProgram(self._backend, writes, reset)


class _FakeReadProgram(ReadProgram):
    """Reads the fake runtime's in-memory DOF state into a program-owned arena."""

    def __init__(self, backend: "_FakeBackend", queries: dict) -> None:
        self._backend = backend
        self._queries = dict(queries)
        keys = tuple(queries)
        width = 2
        self._arena = torch.zeros((backend.num_envs * width,), dtype=torch.float32)
        self._output = self._arena.reshape(backend.num_envs, width)
        self._views = {key: self._arena.reshape(backend.num_envs, width) for key in keys}

    @property
    def arena_bytes(self) -> int:
        return self._arena.numel() * self._arena.element_size()

    def view(self, key: str) -> torch.Tensor:
        return self._views[key]

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self._views)

    def query(self, key: str):
        return self._queries[key]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._output.copy_(self._backend.dof_pos)
        else:
            self._output[env_ids] = self._backend.dof_pos[env_ids]


class _FakeBackend(SimBackend):
    """In-memory backend that records every behavioral call."""

    name = "fake"

    last: "_FakeBackend | None" = None

    def __init__(self, scene, sim, num_envs: int, *, render=None) -> None:
        super().__init__(scene, sim, num_envs, render=render)
        self.num_envs = num_envs
        self.dof_pos = torch.zeros((num_envs, self.num_dof_pos), dtype=torch.float32)
        self.dof_vel = torch.zeros((num_envs, self.num_dof_vel), dtype=torch.float32)
        self.wrench = torch.zeros(num_envs, 6)
        self.ctrl_targets = torch.zeros((num_envs, self.num_actuators), dtype=torch.float32)
        self.step_calls: list[int] = []
        self.status_codes = torch.zeros(num_envs, dtype=torch.int32)
        self.reset_calls: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        self.ctrl_write_count = 0
        self.write_count = 0
        self._write_compiler = _FakeWriteCompiler(self)
        _FakeBackend.last = self

    @property
    def entity_map(self) -> SceneEntityMap:
        return _core_model().entity_map

    @property
    def num_dof_pos(self) -> int:
        return 2

    @property
    def num_dof_vel(self) -> int:
        return 2

    @property
    def num_actuators(self) -> int:
        return 2

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        self.step_calls.append(substeps)
        self.dof_pos += 0.25 * substeps
        if result is not None:
            result.copy_(self.status_codes)

    def _compile_model(self, queries: Iterable[ModelQuery]) -> SimModel:
        del queries
        return _core_model()

    def _compile_reads(self, queries) -> ReadProgram:
        return _FakeReadProgram(self, queries)

    def _compile_writes(self, writes, *, reset: bool, reset_overrides: bool, forward_kinematics: bool) -> WriteProgram:
        return self._write_compiler.compile(writes, reset=reset, forward_kinematics=forward_kinematics)


@dataclass(frozen=True)
class _CtrlActionTerm(ActionTerm):
    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        self.sim["ctrl"].copy_(actions * 2.0)


@configclass(kw_only=True)
class _CtrlActionCfg(ActionCfg):
    actuators: ActuatorSelector | None = ActuatorSelector("robot", names=("routed",))

    @property
    def simbinding(self) -> dict[str, SimWrite]:
        return {} if self.actuators is None else {"ctrl": CtrlTargetsWrite(selection=self.actuators)}

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, (1,))

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        return _CtrlActionTerm()


def _sim_reading_observation(ctx: ManagerContext, dof_pos: torch.Tensor) -> torch.Tensor:
    return dof_pos


@configclass(kw_only=True)
class _SimReadingObservationCfg(ObservationTermCfg):
    def __call__(self, env):
        return ObsTerm(_sim_reading_observation, BodyJointPositionQuery(selection=BodySelector("robot")))


@configclass
class _FakePolicyObsCfg(ManagerObservationGroupCfg):
    terms: dict[str, ObservationTermCfg | None] = {"sim_read": _SimReadingObservationCfg()}


@configclass
class _FakeObservationsCfg(ManagerObservationsCfg):
    policy: _FakePolicyObsCfg = _FakePolicyObsCfg()


def _unit_reward(ctx: ManagerContext) -> torch.Tensor:
    return torch.ones_like(ctx.env_id, dtype=torch.float32)


@configclass(kw_only=True)
class _UnitRewardCfg(RewardTermCfg):
    weight: float = 1.0

    def __call__(self, env):
        return RewardTerm(_unit_reward)


@configclass
class _FakeRewardsCfg(ManagerRewardsCfg):
    unit: _UnitRewardCfg = _UnitRewardCfg()


def _never_termination(ctx: ManagerContext) -> torch.Tensor:
    return torch.zeros_like(ctx.env_id, dtype=torch.bool)


@configclass(kw_only=True)
class _NeverTerminationCfg(TerminationTermCfg):
    def __call__(self, env):
        return TerminationTerm(_never_termination)


@configclass
class _FakeTerminationsCfg(ManagerTerminationsCfg):
    never: _NeverTerminationCfg = _NeverTerminationCfg()


@configclass
class _FakeActionsCfg(ManagerActionsCfg):
    ctrl: _CtrlActionCfg = _CtrlActionCfg()


register_sim_backend("fake-manager", lambda: _FakeBackend)


@configclass
class _FakeManagerCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg()
    actions: ManagerActionsCfg = _FakeActionsCfg()
    observations: ManagerObservationsCfg = _FakeObservationsCfg()
    rewards: ManagerRewardsCfg = _FakeRewardsCfg()
    terminations: ManagerTerminationsCfg = _FakeTerminationsCfg()


def _make_env(num_envs: int = 3) -> ManagerBasedRLEnv:
    return ManagerBasedRLEnv(_FakeManagerCfg(), num_envs=num_envs, backend="fake-manager")


def test_native_model_input_binds_constant_without_compile_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    position = torch.tensor([0.5, -0.5])

    @dataclass(frozen=True)
    class ConstantPositionInput(SimModelDeclaration[torch.Tensor]):
        def resolve(self, model: SimModel, *, context: str) -> torch.Tensor:
            return position

    def score(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
        return position.square().sum().expand(ctx.env_id.shape[0])

    class NativeRewardCfg(RewardTermCfg):
        def __call__(self, ctx: BuildContext) -> RewardTerm:
            assert ctx.model is not None
            return RewardTerm(score, ConstantPositionInput())

    def compile_metadata(self: _FakeBackend, queries: Iterable[ModelQuery]) -> SimModel:
        assert queries == ()
        return _core_model()

    monkeypatch.setattr(_FakeBackend, "_compile_model", compile_metadata)
    env = ManagerBasedRLEnv(
        _FakeManagerCfg(rewards={"metadata": NativeRewardCfg(weight=1.0)}), num_envs=2, backend="fake-manager"
    )
    env.reset()
    state = env.step(torch.zeros(2, 1))
    torch.testing.assert_close(state.reward, torch.full((2,), 0.5 * env.cfg.ctrl_dt))


def test_action_config_snapshot_precedes_compile_and_runtime_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages: list[str] = []
    built: list[ActionTerm] = []
    declarations = {"ctrl": CtrlTargetsWrite(selection=_CtrlActionCfg().actuators), "gain": ActuatorKpQuery()}
    compile_model = _FakeBackend._compile_model
    borrowed_metrics: list[torch.Tensor] = []

    @dataclass(frozen=True)
    class MeasuredCommand(CommandTerm):
        distance: torch.Tensor = metric()

        def update(self, ctx: ManagerContext) -> None:
            pass

        def advance(self, ctx: ManagerContext) -> None:
            pass

        def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
            pass

    class MeasuredCommandCfg(CommandCfg):
        def __call__(self, ctx: BuildContext) -> CommandTerm:
            return MeasuredCommand(torch.zeros(ctx.num_envs, 1))

    @dataclass(frozen=True)
    class GainAction(ActionTerm):
        gain: torch.Tensor

        def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
            self.sim["ctrl"].copy_(actions * self.gain)

    class SnapshotActionCfg(_CtrlActionCfg):
        @property
        def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
            stages.append("declare")
            return declarations

        def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
            stages.append("construct")
            assert tuple(model) == ("gain",)
            assert ctx.actions == {}
            command = ctx.commands["measured"]
            assert isinstance(command, MeasuredCommand)
            assert command.distance.shape == (ctx.num_envs,)
            assert command.distance.dtype == torch.float32
            borrowed_metrics.append(command.distance)
            declarations.clear()
            term = GainAction(model["gain"])
            built.append(term)
            return term

    def compile_with_snapshot(self, queries):
        stages.append("compile")
        assert ActuatorKpQuery() in queries
        # The captured declaration mapping must survive producer mutation.
        declarations.clear()
        model = compile_model(self, queries)
        model.query_values[ActuatorKpQuery()] = torch.tensor([2.0])
        return model

    monkeypatch.setattr(_FakeBackend, "_compile_model", compile_with_snapshot)
    env = ManagerBasedRLEnv(
        _FakeManagerCfg(actions={"ctrl": SnapshotActionCfg()}, commands={"measured": MeasuredCommandCfg()}),
        num_envs=2,
        backend="fake-manager",
    )
    assert stages == ["declare", "compile", "construct"]
    assert borrowed_metrics[0] is env.command_terms["measured"].distance
    assert built == [env.action_terms["ctrl"]]
    assert not declarations
    torch.testing.assert_close(built[0].gain, torch.tensor([2.0]))
    env.apply_action(torch.full((2, 1), 0.25), None)
    torch.testing.assert_close(built[0].sim["ctrl"], torch.full((2, 1), 0.5))


def test_action_query_and_write_share_bound_sim_and_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "compile", lambda function, **kwargs: function)
    built: list[ActionTerm] = []
    seen: list[Mapping[str, torch.Tensor]] = []

    @dataclass(frozen=True)
    class PositionAction(ActionTerm):
        def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
            seen.append(self.sim)
            self.sim["ctrl"].copy_(actions * 2 + self.sim["position"][:, 1:2])

    class PositionCfg(_CtrlActionCfg):
        @property
        def simbinding(self) -> dict[str, SimDataQuery | SimWrite]:
            return {
                "position": BodyJointPositionQuery(selection=BodySelector("robot")),
                "ctrl": CtrlTargetsWrite(selection=self.actuators),
            }

        def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
            assert not model
            term = PositionAction()
            built.append(term)
            return term

    env = ManagerBasedRLEnv(_FakeManagerCfg(actions={"ctrl": PositionCfg()}), num_envs=2, backend="fake-manager")
    assert built == [env.action_terms["ctrl"]]
    env.reset()
    seen.clear()
    before = env.sim.dof_pos[:, 1:2].clone()
    actions = torch.full((2, 1), 0.25)
    env.step(actions)
    torch.testing.assert_close(actions, torch.full((2, 1), 0.25))
    torch.testing.assert_close(built[0].current(), actions)
    torch.testing.assert_close(env.sim.ctrl_targets[:, 1:2], before + 0.5)
    assert env.sim.step_calls == [env.cfg.sim_substeps]
    assert len(seen) == 1
    assert all(sim is built[0].sim for sim in seen)
    assert built[0].sim["position"] is env._runtime._sim_reads.view(
        env._runtime._term_query_keys[BodyJointPositionQuery(selection=BodySelector("robot"))]
    )


def test_compiled_action_reads_live_steps_after_partial_reset(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: compile_torch(fn, backend="eager", fullgraph=True, dynamic=kwargs.get("dynamic")),
    )

    def process(self: _CtrlActionTerm, ctx: RLManagerContext, actions: torch.Tensor) -> None:
        assert torch.compiler.is_compiling()
        self.sim["ctrl"].copy_(actions + ctx.episode_steps[:, None] + ctx.common_steps)

    monkeypatch.setattr(_CtrlActionTerm, "process", process)
    env = _make_env(num_envs=2)
    env.reset()
    actions = torch.full((2, 1), 0.25)
    env.step(actions)
    torch.testing.assert_close(env.sim.ctrl_targets[:, 1], torch.tensor([0.25, 0.25]))
    env.reset(torch.tensor([1]))
    env.step(actions)
    torch.testing.assert_close(env.sim.ctrl_targets[:, 1], torch.tensor([2.25, 1.25]))


def test_config_backend_selection_and_explicit_override() -> None:
    cfg = _FakeManagerCfg(backend="fake-manager")
    env = ManagerBasedRLEnv(cfg, num_envs=2)
    assert isinstance(env.sim, _FakeBackend)
    override = _FakeManagerCfg(backend="not-registered")
    env = ManagerBasedRLEnv(override, num_envs=2, backend="fake-manager")
    assert isinstance(env.sim, _FakeBackend)


@pytest.mark.parametrize("compiled", [False, True])
def test_disabled_declarations_match_omitted_terms_on_fake_backend(
    compiled: bool, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Disabled declarations never contribute reads, writes, slots, or execution."""
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: (
            compile_torch(fn, backend="eager", fullgraph=True, dynamic=kwargs.get("dynamic")) if compiled else fn
        ),
    )
    cfg = _FakeManagerCfg()
    cfg.actions = {"disabled": None, "ctrl": _CtrlActionCfg()}
    cfg.commands = {"disabled": None}
    cfg.rewards = {"disabled": None, "unit": _UnitRewardCfg()}
    cfg.terminations = {"disabled": None, "never": _NeverTerminationCfg()}
    cfg.events = {"disabled": None}
    cfg.observations = {"policy": {"disabled": None, **cfg.observations.policy.to_dict()}}

    disabled = ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    omitted = _make_env()
    actions = torch.full((3, 1), 0.5)
    actual = disabled.step(actions)
    expected = omitted.step(actions)

    assert disabled.manager_layout == omitted.manager_layout
    assert disabled._runtime._sim_reads.keys == omitted._runtime._sim_reads.keys
    assert disabled._runtime._reset_manager.writes == omitted._runtime._reset_manager.writes
    torch.testing.assert_close(actual.obs.policy, expected.obs.policy)
    torch.testing.assert_close(actual.reward, expected.reward)
    torch.testing.assert_close(actual.terminated, expected.terminated)
    assert tuple(actual.reward_terms) == tuple(expected.reward_terms)


def _position_score(ctx: ManagerContext, position: torch.Tensor, scale: float, *, bias: float) -> torch.Tensor:
    return position[:, 0] * scale + bias


def _position_limit(ctx: ManagerContext, *, position: torch.Tensor, limit: float = 100.0) -> torch.Tensor:
    return position[:, 0] > limit


@configclass(kw_only=True)
class _PositionRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(
            _position_score, BodyJointPositionQuery(selection=BodySelector("robot")), 2.0, kwargs={"bias": 1.0}
        )


@pytest.mark.parametrize("backend", ["eager", pytest.param("inductor", marks=pytest.mark.slow)])
def test_functional_terms_share_query_and_fused_evaluate_with_native_terms(
    backend: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch, "compile", lambda fn, **kwargs: compile_torch(fn, **kwargs, backend=backend, fullgraph=True)
    )
    query = BodyJointPositionQuery(selection=BodySelector("robot"))
    cfg = _FakeManagerCfg()
    cfg.observations = {"policy": {"position": _SimReadingObservationCfg()}}
    # Observation and scalar terms declare the same logical input.
    cfg.rewards = {
        "native": _PositionRewardCfg(weight=0.5),
        "functional": FuncRewardCfg(
            func=_position_score, params={"position": query, "scale": 2.0, "bias": 1.0}, weight=0.5
        ),
        "disabled": None,
    }
    cfg.terminations = {
        "limit": FuncTerminationCfg(func=_position_limit, params={"position": query}),
        "higher_limit": FuncTerminationCfg(func=_position_limit, params={"position": query, "limit": 200.0}),
    }
    env = ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    state = env.step(torch.full((3, 1), 0.5))
    expected = (env.sim.dof_pos[:, 0] * 2.0 + 1.0) * cfg.ctrl_dt
    torch.testing.assert_close(state.reward, expected)
    torch.testing.assert_close(state.reward_terms["native"], expected * 0.5)
    torch.testing.assert_close(state.reward_terms["functional"], expected * 0.5)
    assert not state.terminated.any()
    assert tuple(term.name for term in env.manager_layout.terminations) == ("limit", "higher_limit")
    # Auto-collected declarations for equal term arguments collapse to one.
    assert len(env._runtime._sim_reads.keys) == 1
    assert env._runtime._sim_reads.query(env._runtime._term_query_keys[query]) == query


@pytest.mark.parametrize("compiled", [False, True])
def test_reward_runtime_updates_before_scoring_and_resets_only_episode_rows(
    compiled: bool, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: compile_torch(fn, **kwargs, backend="eager", fullgraph=True) if compiled else fn,
    )
    calls: list[str] = []

    def baseline(ctx: ManagerContext) -> torch.Tensor:
        if not compiled:
            calls.append("baseline")
        return torch.ones_like(ctx.env_id, dtype=torch.float32)

    @dataclass(frozen=True)
    class Accumulator(RewardRuntime):
        total: torch.Tensor

        def update(self, ctx: RLManagerContext, bonus: float, *, position: torch.Tensor) -> None:
            assert torch.compiler.is_compiling() == compiled
            if not compiled:
                calls.append("update")
            self.total.add_(position[:, 0] + bonus * ctx.terminated)

        def compute(self, ctx: ManagerContext) -> torch.Tensor:
            assert torch.compiler.is_compiling() == compiled
            if not compiled:
                calls.append("compute")
            return self.total

        def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
            assert torch.compiler.is_compiling() == compiled
            self.total[env_ids] = 0.0

    @configclass(kw_only=True)
    class AccumulatorCfg(RewardTermCfg):
        def __call__(self, ctx: BuildContext) -> RewardTerm:
            runtime = Accumulator(torch.full((ctx.num_envs,), -1.0))
            return RewardTerm(
                runtime, 2.0, kwargs={"position": BodyJointPositionQuery(selection=BodySelector("robot"))}
            )

    cfg = _FakeManagerCfg(
        rewards={
            "baseline": FuncRewardCfg(func=baseline, weight=1.0),
            "score": AccumulatorCfg(weight=2.0),
            "silent": AccumulatorCfg(weight=0.0),
        },
        terminations={"selected": FuncTerminationCfg(func=_selected_metric_termination)},
    )
    env = ManagerBasedRLEnv(cfg, num_envs=4, backend="fake-manager")
    env.reset()
    assert not calls
    actions = torch.zeros(4, 1)
    first = env.step(actions)
    if not compiled:
        assert calls == ["update", "update", "baseline", "compute", "compute"]
    position = first.obs.policy[1, 0].clone()
    expected = position + torch.tensor([2.0, 0.0, 2.0, 0.0])
    torch.testing.assert_close(first.reward, (1.0 + 2.0 * expected) * cfg.ctrl_dt)
    torch.testing.assert_close(first.reward_terms["silent"], torch.zeros(4))

    # Reusing the config must not clear the first environment's accumulator.
    other = ManagerBasedRLEnv(cfg, num_envs=4, backend="fake-manager")
    other.reset()

    # Rows 0 and 2 ended automatically. Both remaining simulators restart,
    # but only row 3 starts a new episode; row 1 keeps its first sample.
    env.reset(torch.tensor([3]), sim_reset_ids=torch.tensor([1]))
    second = env.step(actions)
    expected[1] += position
    torch.testing.assert_close(second.reward_terms["score"], 2.0 * expected * cfg.ctrl_dt)


@dataclass(frozen=True)
class _PositionSum(ObservationRuntime):
    total: torch.Tensor

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        self.total[env_ids] = env_ids[:, None].float() + 1.0

    def compute(self, ctx: ManagerContext, *, position: torch.Tensor) -> torch.Tensor:
        self.total.add_(position[:, :1])
        return self.total


@configclass(kw_only=True)
class _PositionSumCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(
            _PositionSum(torch.zeros(ctx.num_envs, 1)),
            kwargs={"position": BodyJointPositionQuery(selection=BodySelector("robot"))},
        )


def test_observation_runtime_reads_reset_positions_and_preserves_sim_only_state() -> None:
    cfg = _FakeManagerCfg(observations={"policy": {"sum": _PositionSumCfg(history_length=2)}})
    env = ManagerBasedRLEnv(cfg, num_envs=4, backend="fake-manager")
    state = env.reset()
    initial = env.sim.dof_pos[:, :1] + torch.arange(1, 5)[:, None]
    torch.testing.assert_close(state.obs.policy, initial.expand(-1, 2))

    env.sim.dof_pos[:, 0] += torch.arange(4)
    actions = torch.zeros(4, 1)
    state = env.step(actions)
    first = initial + env.sim.dof_pos[:, :1]
    torch.testing.assert_close(state.obs.policy, torch.cat((initial, first), dim=1))

    # The fake backend restores positions for rows 1, 2 and 3. Only the two
    # new episodes seed their accumulator and repeat-fill their history.
    ids = torch.tensor([3, 1])
    state = env.reset(ids, sim_reset_ids=torch.tensor([2]))
    expected = torch.cat((first, first + env.sim.dof_pos[:, :1]), dim=1)
    expected[ids] = initial[ids].expand(-1, 2)
    torch.testing.assert_close(state.obs.policy, expected)

    # Reading a published frame neither samples again nor appends another history entry.
    current = expected[:, -1:]
    env.compute_observation(state)
    env.compute_observation(state)
    torch.testing.assert_close(state.obs.policy, expected)
    state = env.step(actions)
    torch.testing.assert_close(state.obs.policy, torch.cat((current, current + env.sim.dof_pos[:, :1]), dim=1))
    state = env.reset()
    torch.testing.assert_close(state.obs.policy, initial.expand(-1, 2))


def test_observation_runtime_samples_once_after_auto_reset() -> None:
    cfg = _FakeManagerCfg(
        observations={"policy": {"sum": _PositionSumCfg(history_length=2, scale=2.0)}},
        terminations={"timeout": FuncTerminationCfg(func=_selected_metric_termination, time_out=True)},
    )
    env = ManagerBasedRLEnv(cfg, num_envs=4, backend="fake-manager")
    env.reset()
    initial = env.sim.dof_pos[:, :1] + torch.arange(1, 5)[:, None]
    env.sim.dof_pos[:, 0] += torch.arange(4)
    endpoint = env.sim.dof_pos[:, :1] + 0.25 * cfg.sim_substeps
    state = env.step(torch.zeros(4, 1))
    window = 2.0 * torch.cat((initial, initial + endpoint), dim=1)
    done = torch.tensor([0, 2])
    window[done] = 2.0 * initial[done].expand(-1, 2)
    torch.testing.assert_close(state.obs.policy, window)


@pytest.mark.parametrize("flatten", [True, False])
def test_mixed_auto_reset_samples_refreshed_sim_rows_without_clearing_history(flatten: bool) -> None:
    def request_reset(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        ctx.sim_reset_requested[1, 0] = True

    group = ManagerObservationGroupCfg(
        terms={"sum": _PositionSumCfg(), "position": _SimReadingObservationCfg()},
        history_length=2,
        flatten_history_dim=flatten,
    )
    cfg = _FakeManagerCfg(
        observations={"policy": group},
        events={"request": FuncEventCfg(mode="post_physics", func=request_reset)},
        terminations={"timeout": FuncTerminationCfg(func=_selected_metric_termination, time_out=True)},
    )
    env = ManagerBasedRLEnv(cfg, num_envs=4, backend="fake-manager")
    env.reset()
    initial = env.sim.dof_pos[1].clone()
    env.sim.dof_pos[1, 0] += 4
    state = env.step(torch.zeros(4, 1))
    first = initial[0] + 2
    sensor = torch.stack((first, first + initial[0]))
    position = initial.expand(2, -1)
    expected = torch.cat((sensor[:, None], position), dim=1)
    if flatten:
        expected = torch.cat((sensor, position.flatten()))
    torch.testing.assert_close(state.obs.policy[1], expected)


def test_cached_observation_preserves_noise_and_rng_on_repeated_reads() -> None:
    group = ManagerObservationGroupCfg(
        terms={"sum": _PositionSumCfg(history_length=2, noise=UniformNoiseCfg(amplitude=0.2))},
        enable_corruption=True,
    )
    env = ManagerBasedRLEnv(_FakeManagerCfg(observations={"policy": group}), num_envs=3, backend="fake-manager")
    state = env.reset()
    first = state.obs.policy.clone()
    torch.testing.assert_close(first[:, 0], first[:, 1])
    state = env.step(torch.zeros(3, 1))
    published = state.obs.policy.clone()
    torch.testing.assert_close(published[:, 0], first[:, 1])
    rng = torch.get_rng_state()
    env.compute_observation(state)
    torch.testing.assert_close(state.obs.policy, published, rtol=0, atol=0)
    assert torch.equal(rng, torch.get_rng_state())
    state = env.reset(torch.tensor([1]))
    torch.testing.assert_close(state.obs.policy[[0, 2], 0], published[[0, 2], 1], rtol=0, atol=0)
    torch.testing.assert_close(state.obs.policy[1, 0], state.obs.policy[1, 1])


def test_observation_runtime_samples_derived_command_after_full_reset() -> None:
    @dataclass(frozen=True)
    class Derived(CommandTerm):
        def update(self, ctx: ManagerContext) -> None:
            self.command.copy_(ctx.common_steps.float() + 2.0)

        def advance(self, ctx: ManagerContext) -> None:
            pass

        def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
            self.command[env_ids] = 0.0

    @configclass
    class DerivedCfg(CommandCfg):
        def __call__(self, ctx: BuildContext) -> CommandTerm:
            return Derived(torch.zeros(ctx.num_envs, 1))

    @configclass(kw_only=True)
    class CommandSumCfg(ObservationTermCfg):
        def __call__(self, ctx: BuildContext) -> ObsTerm:
            return ObsTerm(
                _PositionSum(torch.zeros(ctx.num_envs, 1)), kwargs={"position": ctx.commands["target"].command}
            )

    cfg = _FakeManagerCfg(commands={"target": DerivedCfg()}, observations={"policy": {"sum": CommandSumCfg()}})
    env = ManagerBasedRLEnv(cfg, num_envs=2, backend="fake-manager")
    for _ in range(2):
        state = env.reset()
        target = env.command_terms["target"].command
        assert (target > 0).all()
        torch.testing.assert_close(state.obs.policy, target + torch.tensor([[1.0], [2.0]]))
        env.step(torch.zeros(2, 1))


def test_manager_env_steps_on_fake_backend() -> None:
    env = _make_env()
    runtime = _FakeBackend.last

    state = env.step(torch.full((3, 1), 0.5, dtype=torch.float32))

    assert runtime.step_calls == [env.cfg.sim_substeps]
    # ctrl routing: only the "routed" actuator receives the doubled action.
    assert runtime.ctrl_write_count == 1
    np.testing.assert_allclose(runtime.ctrl_targets[:, 0], np.zeros(3, dtype=np.float32))
    np.testing.assert_allclose(runtime.ctrl_targets[:, 1], np.full(3, 1.0, dtype=np.float32))
    # observations reflect the sim snapshot read through the fake provider.
    np.testing.assert_allclose(state.obs.policy, runtime.dof_pos)
    # Manager rewards are scaled by the control dt.
    np.testing.assert_allclose(state.reward, np.full(3, env.cfg.ctrl_dt, dtype=np.float32))


@pytest.mark.parametrize("failed_reward", [1.0, float("nan"), float("inf")])
def test_engine_error_terminates_and_resets_only_failed_rows(failed_reward: float, monkeypatch) -> None:
    env = _make_env()
    runtime = _FakeBackend.last
    env.reset()
    compute_transition = env.compute_transition

    def transition_with_failed_reward(state):
        compute_transition(state)
        state.reward[1] = failed_reward
        state.reward_terms["unit"][1] = failed_reward

    monkeypatch.setattr(env, "compute_transition", transition_with_failed_reward)
    status = env.engine_error_codes
    runtime.status_codes[1] = 7
    runtime.reset_calls.clear()

    state = env.step(torch.full((3, 1), 0.5))

    assert state.terminated.tolist() == [False, True, False]
    assert not bool(state.truncated.any())
    assert state.episode_steps.tolist() == [1, 0, 1]
    assert env.engine_error_mask.tolist() == [False, True, False]
    assert status is env.engine_error_codes
    assert status.tolist() == [0, 7, 0]
    torch.testing.assert_close(state.reward, torch.tensor([env.cfg.ctrl_dt, 0.0, env.cfg.ctrl_dt]))
    torch.testing.assert_close(state.reward_terms["unit"], state.reward)
    assert len(runtime.reset_calls) == 1
    assert runtime.reset_calls[0][0].tolist() == [1]
    torch.testing.assert_close(state.obs.policy, runtime.dof_pos)
    torch.testing.assert_close(state.obs.policy[1], torch.tensor([0.5, -0.5]))
    torch.testing.assert_close(state.obs.policy[0], torch.tensor([0.5, -0.5]) + 0.25 * env.cfg.sim_substeps)

    monkeypatch.setattr(env, "compute_transition", compute_transition)
    runtime.status_codes.zero_()
    runtime.reset_calls.clear()
    state = env.step(torch.zeros(3, 1))

    assert not bool(state.done.any())
    assert not bool(env.engine_error_mask.any())
    assert not bool(status.any())
    torch.testing.assert_close(state.reward_terms["unit"], torch.full((3,), env.cfg.ctrl_dt))
    assert state.episode_steps.tolist() == [2, 1, 2]
    assert not runtime.reset_calls


def test_public_reset_restarts_only_episode_lane_counters() -> None:
    env = _make_env()
    env.reset()
    env._episode_steps.copy_(torch.tensor([5, 6, 7]))
    env.reset(torch.tensor([0]), sim_reset_ids=torch.tensor([1]))
    assert env._episode_steps.tolist() == [0, 6, 7]


def test_partial_reset_hands_canonical_rows_to_runtime_and_clears_ctrl() -> None:
    env = _make_env()
    runtime = _FakeBackend.last

    env.reset()
    runtime.reset_calls.clear()
    env.step(torch.full((3, 1), 0.5, dtype=torch.float32))
    assert runtime.ctrl_targets[1, 1] == np.float32(1.0)

    env._runtime._termination_manager.terminated[:] = torch.tensor([False, True, False])
    env._reset_done_envs()

    assert len(runtime.reset_calls) == 1
    env_ids, rows = runtime.reset_calls[0]
    np.testing.assert_array_equal(env_ids, [1])
    # The default reset term filled the canonical rows with model defaults.
    np.testing.assert_allclose(rows, np.asarray([[0.5, -0.5]], dtype=np.float32))
    np.testing.assert_allclose(runtime.dof_pos[1], [0.5, -0.5])
    # The frontend ctrl buffer mirrors the backend's reset-time clearing.
    np.testing.assert_allclose(env.action_terms["ctrl"].sim["ctrl"][1], np.zeros(1, dtype=np.float32))


@pytest.mark.parametrize("compiled", [False, True])
def test_reset_dispatch_gathers_explicit_ids_and_scatters_compact_outputs(
    compiled: bool, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    # Keep these fullgraph variants independent of other manager schedules.
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: (
            compile_torch(fn, backend="eager", fullgraph=True, dynamic=kwargs.get("dynamic")) if compiled else fn
        ),
    )

    def reset_position(
        context: ManagerContext,
        selected: torch.Tensor,
        outputs: Mapping[str, torch.Tensor],
        offset: float,
        dof_pos: torch.Tensor,
    ) -> None:
        outputs["joint_position"].copy_(dof_pos[selected] + offset)

    @configclass
    class PositionResetCfg(EventCfg):
        mode: str = "sim_reset"

        def __call__(self, ctx: BuildContext) -> EventTerm:
            return EventTerm(
                reset_position,
                {"joint_position": JointPositionWrite(selection=JointSelector("robot"))},
                10.0,
                BodyJointPositionQuery(selection=BodySelector("robot")),
                mode="sim_reset",
            )

    @configclass
    class EventsCfg(ManagerEventsCfg):
        position: PositionResetCfg = PositionResetCfg()

    env = ManagerBasedRLEnv(_FakeManagerCfg(events=EventsCfg()), num_envs=4, backend="fake-manager")
    env.reset()
    before = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    env.sim.dof_pos.copy_(before)
    env._runtime._refresh_sim_reads()

    env.reset(torch.tensor([3, 0]), sim_reset_ids=torch.tensor([2]))
    expected = before.clone()
    expected[[3, 0, 2]] += 10.0
    torch.testing.assert_close(env.sim.dof_pos, expected)

    env.reset(torch.tensor([1]))
    expected[1] += 10.0
    torch.testing.assert_close(env.sim.dof_pos, expected)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("params", [{"scale": 2.0}, {"bias": 7.0, "offset": 3.0, "scale": 2.0}])
def test_functional_reset_event_kwargs_reach_resolver_and_runtime(
    compiled: bool,
    params: dict[str, float],
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: (
            compile_torch(fn, backend="eager", fullgraph=True, dynamic=kwargs.get("dynamic")) if compiled else fn
        ),
    )

    def reset_position(
        ctx: ManagerContext,
        env_ids: torch.Tensor,
        *,
        writes: Mapping[str, torch.Tensor],
        scale: float,
        offset: float = 10.0,
        bias: float = 1.0,
        dof_pos: torch.Tensor,
    ) -> None:
        assert ctx.env_id.shape == (4,)
        assert writes["joint_position"].shape == (env_ids.numel(), 2)
        writes["joint_position"].copy_(dof_pos[env_ids] * scale + offset + bias)

    cfg = _FakeManagerCfg(
        events={
            "position": FuncEventCfg(
                func=reset_position,
                params={
                    **params,
                    "dof_pos": BodyJointPositionQuery(selection=BodySelector("robot")),
                    "writes": {"joint_position": JointPositionWrite(selection=JointSelector("robot"))},
                },
                mode="sim_reset",
            )
        }
    )
    env = ManagerBasedRLEnv(cfg, num_envs=4, backend="fake-manager")
    env.reset()
    before = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    env.sim.dof_pos.copy_(before)
    env._runtime._refresh_sim_reads()
    env.sim.reset_calls.clear()
    expected = before.clone()
    shift = params.get("offset", 10.0) + params.get("bias", 1.0)

    # Unsorted episode ids and a sim-only lane retain original row identity.
    env.reset(torch.tensor([3, 0]), sim_reset_ids=torch.tensor([2]))
    expected[[3, 0, 2]] = before[[3, 0, 2]] * 2.0 + shift
    torch.testing.assert_close(env.sim.dof_pos, expected)
    torch.testing.assert_close(env.sim.reset_calls[-1][0], torch.tensor([3, 0, 2]))
    torch.testing.assert_close(env.sim.reset_calls[-1][1], expected[[3, 0, 2]])

    # A different compact K exercises the same reset runtime and static kwargs.
    env.reset(torch.tensor([1]))
    expected[1] = before[1] * 2.0 + shift
    torch.testing.assert_close(env.sim.dof_pos, expected)
    assert len(env.sim.reset_calls) == 2


def test_startup_runs_once_on_full_batch_before_initial_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    samples = []

    def sample(ctx: ManagerContext, env_ids: torch.Tensor, *, position: torch.Tensor) -> None:
        samples.append(position[env_ids].clone())

    def seed_position(ctx: ManagerContext, env_ids: torch.Tensor, *, position: torch.Tensor) -> None:
        position.copy_(env_ids[:, None] + 10)

    position = BodyJointPositionQuery(selection=BodySelector("robot"))
    cfg = _FakeManagerCfg(
        events={
            "seed_position": FuncEventCfg(
                mode="startup",
                func=seed_position,
                params={"position": JointPositionWrite(selection=JointSelector("robot"))},
            ),
            "startup_sample": FuncEventCfg(mode="startup", func=sample, params={"position": position}),
            "reset_sample": FuncEventCfg(mode="sim_reset", func=sample, params={"position": position}),
        }
    )
    env = ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    assert not samples
    initial = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    env.sim.dof_pos.copy_(initial)
    env.reset()
    startup_snapshot, reset_snapshot = samples
    torch.testing.assert_close(startup_snapshot, initial)
    torch.testing.assert_close(reset_snapshot, torch.tensor([[10.0, 10.0], [11.0, 11.0], [12.0, 12.0]]))
    torch.testing.assert_close(env.sim.dof_pos, torch.tensor([[0.5, -0.5]]).expand_as(initial))
    env.reset(torch.tensor([2]), sim_reset_ids=torch.tensor([0]))
    env.reset()
    assert len(samples) == 4  # One startup and three resets, including both initializations.
    assert env.sim.write_count == 1


@pytest.mark.parametrize("compiled", [False, True])
def test_reset_events_share_reset_program_and_lifecycle(
    compiled: bool, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Reset events follow declaration order, share one commit, and never run per step."""
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: (
            compile_torch(fn, backend="eager", fullgraph=True, dynamic=kwargs.get("dynamic")) if compiled else fn
        ),
    )
    progress = torch.zeros(4)

    def reset_position(
        ctx: ManagerContext,
        env_ids: torch.Tensor,
        outputs: Mapping[str, torch.Tensor],
        order: torch.Tensor,
        dof_pos: torch.Tensor,
    ) -> None:
        assert ctx.env_id.shape == (4,)
        assert outputs["joint_position"].shape == (env_ids.numel(), 2)
        order[env_ids] = 1.0
        outputs["joint_position"].copy_(dof_pos[env_ids] + 10.0)

    def reset_velocity(
        ctx: ManagerContext,
        env_ids: torch.Tensor,
        outputs: Mapping[str, torch.Tensor],
        order: torch.Tensor,
        digit: float,
    ) -> None:
        assert ctx.env_id.shape == (4,)
        assert outputs["velocity"].shape == (env_ids.numel(), 1)
        order[env_ids] = order[env_ids] * 10.0 + digit
        outputs["velocity"].copy_((order[env_ids] + ctx.env_id[env_ids])[:, None])

    @configclass
    class PositionResetCfg(EventCfg):
        mode: str = "sim_reset"

        def __call__(self, ctx: BuildContext) -> EventTerm:
            return EventTerm(
                reset_position,
                {"joint_position": JointPositionWrite(selection=JointSelector("robot"))},
                progress,
                BodyJointPositionQuery(selection=BodySelector("robot")),
                mode="sim_reset",
            )

    @configclass(kw_only=True)
    class VelocityResetEventCfg(EventCfg):
        mode: str = "sim_reset"
        joint: str = "left"
        digit: float = 2.0

        def __call__(self, ctx: BuildContext) -> EventTerm:
            return EventTerm(
                reset_velocity,
                {"velocity": JointVelocityWrite(selection=JointSelector(entity=None, names=(self.joint,)))},
                progress,
                self.digit,
                mode="sim_reset",
            )

    cfg = _FakeManagerCfg(
        events={
            "position": PositionResetCfg(),
            "first": VelocityResetEventCfg(),
            "second": VelocityResetEventCfg(joint="right", digit=3.0),
        },
    )
    env = ManagerBasedRLEnv(cfg, num_envs=4, backend="fake-manager")
    backend = env.sim
    assert tuple(env._runtime._reset_manager.writes) == ("position", "first", "second")
    env.reset()
    assert len(backend.reset_calls) == 1
    torch.testing.assert_close(progress, torch.full((4,), 123.0))
    torch.testing.assert_close(backend.dof_vel[:, 0], torch.arange(4) + 12.0)
    torch.testing.assert_close(backend.dof_vel[:, 1], torch.arange(4) + 123.0)

    before = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    backend.dof_pos.copy_(before)
    env._runtime._refresh_sim_reads()
    backend.dof_vel.fill_(-5.0)
    progress.zero_()
    backend.reset_calls.clear()
    env._episode_steps.copy_(torch.tensor([5, 6, 7, 8]))
    env.reset(torch.tensor([3, 0]), sim_reset_ids=torch.tensor([2]))
    assert len(backend.reset_calls) == 1
    torch.testing.assert_close(backend.reset_calls[0][0], torch.tensor([3, 0, 2]))
    expected = before.clone()
    expected[[3, 0, 2]] += 10.0
    torch.testing.assert_close(backend.dof_pos, expected)
    torch.testing.assert_close(progress, torch.tensor([123.0, 0.0, 123.0, 123.0]))
    torch.testing.assert_close(backend.dof_vel[:, 0], torch.tensor([12.0, -5.0, 14.0, 15.0]))
    torch.testing.assert_close(backend.dof_vel[:, 1], torch.tensor([123.0, -5.0, 125.0, 126.0]))
    assert env._episode_steps.tolist() == [0, 6, 7, 0]

    # A pure sim-only reset executes events without restarting the episode.
    progress.zero_()
    env.reset(torch.empty(0, dtype=torch.int64), sim_reset_ids=torch.tensor([1]))
    assert len(backend.reset_calls) == 2
    torch.testing.assert_close(progress, torch.tensor([0.0, 123.0, 0.0, 0.0]))
    assert env._episode_steps.tolist() == [0, 6, 7, 0]

    progress.zero_()
    backend.reset_calls.clear()
    env.step(torch.zeros(4, 1))
    assert not backend.reset_calls
    torch.testing.assert_close(progress, torch.zeros(4))

    # Engine failures exercise the automatic episode-reset path.
    backend.status_codes[2] = 7
    state = env.step(torch.zeros(4, 1))
    assert state.terminated.tolist() == [False, False, True, False]
    assert len(backend.reset_calls) == 1
    torch.testing.assert_close(backend.reset_calls[0][0], torch.tensor([2]))
    torch.testing.assert_close(progress, torch.tensor([0.0, 0.0, 123.0, 0.0]))
    torch.testing.assert_close(backend.dof_vel[2], torch.tensor([14.0, 125.0]))


def test_reset_event_route_conflicts_are_validated_by_backend_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    def reset_velocity(ctx: ManagerContext, env_ids: torch.Tensor, outputs: Mapping[str, torch.Tensor]) -> None:
        outputs["velocity"].zero_()

    @configclass
    class VelocityResetCfg(EventCfg):
        mode: str = "sim_reset"

        def __call__(self, ctx: BuildContext) -> EventTerm:
            return EventTerm(
                reset_velocity,
                {"velocity": JointVelocityWrite(selection=JointSelector(entity=None, names=("left",)))},
                mode="sim_reset",
            )

    compile_writes = _FakeWriteCompiler.compile
    checked_reset_programs = []

    def reject_duplicate_routes(self, writes, *, reset: bool = False, forward_kinematics: bool = True) -> WriteProgram:
        if reset:
            checked_reset_programs.append(dict(writes))
            compiler = Mock(spec=SimWriteCompiler)
            compiler.entity_map = self._backend.entity_map
            routes = []
            for key, write in writes.items():
                if isinstance(write, JointVelocityWrite):
                    write.compile_with(compiler, key)
                    routes.append(compiler.compile_joint_velocity.call_args.args[1])
            if len(routes) != len(set(routes)):
                raise ValueError("backend duplicate reset route")
        return compile_writes(self, writes, reset=reset, forward_kinematics=forward_kinematics)

    monkeypatch.setattr(_FakeWriteCompiler, "compile", reject_duplicate_routes)
    cfg = _FakeManagerCfg(
        events={"control": VelocityResetCfg(), "noise": _NoiseEventCfg(mode="sim_reset")},
    )
    with pytest.raises(ValueError, match="backend duplicate reset route"):
        ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    assert len(checked_reset_programs) == 1
    assert len(checked_reset_programs[0]) == 2


def test_reset_event_names_preserve_independent_write_namespaces() -> None:
    cfg = _FakeManagerCfg(
        events={
            "first": _NoiseEventCfg(mode="sim_reset"),
            "first.noise": _VelocityEventCfg(mode="sim_reset"),
        },
    )
    env = ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    env.reset()
    torch.testing.assert_close(env.sim.dof_vel, torch.full((3, 2), 3.0))
    assert len(env.sim.reset_calls) == 1


def test_reset_dynamic_rows_preserve_mapping_writes_and_frozen_state(request: pytest.FixtureRequest) -> None:
    """Compact write views reuse backend storage across changing K values.

    The reset term intentionally receives an ordinary ``Mapping`` and a nested
    frozen dataclass carrying caller-owned tensors, with an in-memory backend.
    """
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)

    @dataclass(frozen=True, slots=True)
    class _NestedState:
        values: torch.Tensor

    @dataclass(frozen=True, slots=True)
    class _ResetState:
        nested: _NestedState

    state = _ResetState(_NestedState(torch.tensor([[100.0, 101.0], [200.0, 201.0], [300.0, 301.0], [400.0, 401.0]])))
    write_addresses: list[int] = []

    @torch.compiler.disable
    def record_storage(output: torch.Tensor) -> None:
        write_addresses.append(output.data_ptr())

    def reset_selected(
        context: ManagerContext,
        selected: torch.Tensor,
        outputs: Mapping[str, torch.Tensor],
        frozen_state: _ResetState,
    ) -> None:
        # Keep the dynamic staging axis live across a deliberate graph break.
        torch._dynamo.graph_break()
        record_storage(outputs["joint_position"])
        outputs["joint_position"].copy_(frozen_state.nested.values[selected])

    @configclass(kw_only=True)
    class DynamicResetCfg(EventCfg):
        mode: str = "sim_reset"

        def __call__(self, ctx: BuildContext) -> EventTerm:
            return EventTerm(
                reset_selected,
                {"joint_position": JointPositionWrite(selection=JointSelector("robot"))},
                state,
                mode="sim_reset",
            )

    @configclass
    class DynamicEventsCfg(ManagerEventsCfg):
        selected: DynamicResetCfg = DynamicResetCfg()

    cfg = _FakeManagerCfg(events=DynamicEventsCfg())
    env = ManagerBasedRLEnv(cfg, num_envs=4, backend="fake-manager")
    env.reset()
    runtime = _FakeBackend.last
    runtime.reset_calls.clear()

    for ids in (
        torch.tensor([3, 0, 2]),
        torch.tensor([2, 1, 0]),
        torch.tensor([1]),
        torch.tensor([2, 0]),
        torch.tensor([0, 3, 1]),
        torch.arange(4),
    ):
        state.nested.values.add_(1.0)
        before = runtime.dof_pos.clone()
        env.reset(ids)
        expected = state.nested.values[ids]
        torch.testing.assert_close(runtime.dof_pos[ids], expected)
        torch.testing.assert_close(runtime.reset_calls[-1][1], expected)
        untouched = torch.ones(4, dtype=torch.bool)
        untouched[ids] = False
        torch.testing.assert_close(runtime.dof_pos[untouched], before[untouched])
    assert write_addresses
    assert len(set(write_addresses)) == 1
    assert env._runtime._reset_manager.buffers[0].data_ptr() not in write_addresses


def _event_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    outputs: Mapping[str, torch.Tensor],
) -> None:
    outputs["velocity"].fill_(3.0)


@configclass(kw_only=True)
class _VelocityEventCfg(EventCfg):
    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            _event_velocity, {"velocity": JointVelocityWrite(selection=JointSelector(entity=None, names=("right",)))}
        )


def _event_position_reward(ctx: ManagerContext, dof_pos: torch.Tensor) -> torch.Tensor:
    return dof_pos[:, 0]


@configclass(kw_only=True)
class _EventPositionRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(_event_position_reward, BodyJointPositionQuery(selection=BodySelector("robot")))


def _event_position_termination(ctx: ManagerContext, dof_pos: torch.Tensor) -> torch.Tensor:
    return dof_pos[:, 0] > 2.0


@configclass(kw_only=True)
class _EventPositionTerminationCfg(TerminationTermCfg):
    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(_event_position_termination, BodyJointPositionQuery(selection=BodySelector("robot")))


def test_interval_event_prephysics_visibility_and_reset_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    # Compile mechanics are tested separately; this protects lifecycle wiring.
    monkeypatch.setattr(torch, "compile", lambda function, **kwargs: function)
    cfg = _FakeManagerCfg(
        ctrl_dt=0.02,
        events={"control": _VelocityEventCfg(interval_range_s=(0.04, 0.04))},
        rewards={"position": _EventPositionRewardCfg(weight=1.0)},
    )
    env = ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    env.reset()
    backend = env.sim
    original_step = backend.step

    def step(substeps: int, result: torch.Tensor | None = None) -> None:
        backend.dof_pos.add_(backend.dof_vel[:, 1:2])
        original_step(substeps, result)

    monkeypatch.setattr(backend, "step", step)
    actions = torch.zeros(3, 1)
    env.step(actions)
    env.reset(torch.tensor([2]), sim_reset_ids=torch.tensor([0]))
    before = backend.dof_pos.clone()
    state = env.step(actions)
    # Rows 0/1 fire now; row 2 was episode-reset and its timer restarts.
    expected = before + 0.25 * cfg.sim_substeps
    expected[:2] += 3.0
    torch.testing.assert_close(state.obs["policy"], expected)
    torch.testing.assert_close(state.reward, expected[:, 0] * cfg.ctrl_dt)
    torch.testing.assert_close(backend.dof_vel[:, 1], torch.tensor([3.0, 3.0, 0.0]))


def test_due_interval_write_precedes_step_event_write(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "compile", lambda function, **kwargs: function)
    cfg = _FakeManagerCfg(
        ctrl_dt=0.02,
        events={
            "step": _functional_velocity_cfg("right", 5.0),
            "interval": _VelocityEventCfg(interval_range_s=(0.02, 0.02)),
        },
    )
    env = ManagerBasedRLEnv(cfg, num_envs=2, backend="fake-manager")
    env.step(torch.zeros(2, 1))
    # Both writes target the same state: the later step event wins, even when
    # the interval event was declared last.
    torch.testing.assert_close(env.sim.dof_vel[:, 1], torch.full((2,), 5.0))
    assert env.sim.write_count == 2


def test_interval_event_affects_current_transition_termination(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "compile", lambda function, **kwargs: function)
    cfg = _FakeManagerCfg(
        ctrl_dt=0.02,
        events={"control": _VelocityEventCfg(interval_range_s=(0.02, 0.02))},
        terminations={"position": _EventPositionTerminationCfg()},
    )
    env = ManagerBasedRLEnv(cfg, num_envs=2, backend="fake-manager")
    backend = env.sim
    original_step = backend.step

    def step(substeps: int, result: torch.Tensor | None = None) -> None:
        backend.dof_pos.add_(backend.dof_vel[:, 1:2])
        original_step(substeps, result)

    monkeypatch.setattr(backend, "step", step)
    state = env.step(torch.zeros(2, 1))
    assert state.terminated.tolist() == [True, True]
    assert len(backend.reset_calls) == 2  # Initialization plus current-transition auto-reset.
    assert state.episode_steps.tolist() == [0, 0]


def _velocity_noise(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    output: torch.Tensor,
) -> None:
    output.fill_(3.0)


@configclass(kw_only=True)
class _NoiseEventCfg(EventCfg):
    mode: str = "step"

    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            _velocity_noise,
            kwargs={"output": JointVelocityWrite(selection=JointSelector(entity=None, names=("left",)))},
            mode=self.mode,
        )


def test_prephysics_rejects_overlapping_action_and_event_state_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    compile_writes = _FakeWriteCompiler.compile

    def reject_duplicate_routes(self, writes, *, reset: bool = False, forward_kinematics: bool = True) -> WriteProgram:
        compiler = Mock(spec=SimWriteCompiler)
        compiler.entity_map = self._backend.entity_map
        routes = []
        for key, write in writes.items():
            if isinstance(write, JointVelocityWrite):
                write.compile_with(compiler, key)
                routes.append(compiler.compile_joint_velocity.call_args.args[1])
        if not reset and len(routes) != len(set(routes)):
            raise ValueError("backend duplicate pre-physics route")
        return compile_writes(self, writes, reset=reset, forward_kinematics=forward_kinematics)

    monkeypatch.setattr(_FakeWriteCompiler, "compile", reject_duplicate_routes)

    @configclass(kw_only=True)
    class VelocityActionCfg(_CtrlActionCfg):
        @property
        def simbinding(self) -> dict[str, SimWrite]:
            return {
                **super().simbinding,
                "velocity": JointVelocityWrite(selection=JointSelector("robot", names=("left",))),
            }

    events = {"first": _NoiseEventCfg()}
    actions = {"ctrl": VelocityActionCfg()}
    with pytest.raises(ValueError, match="backend duplicate pre-physics route"):
        ManagerBasedRLEnv(_FakeManagerCfg(events=events, actions=actions), num_envs=3, backend="fake-manager")


def test_preinitialize_action_only_fills_buffers_without_simulator_writes() -> None:
    env = ManagerBasedRLEnv(_FakeManagerCfg(events={"noise": _NoiseEventCfg()}), num_envs=3, backend="fake-manager")
    backend = env.sim
    initial_ctrl = backend.ctrl_targets.clone()
    initial_velocity = backend.dof_vel.clone()

    env.apply_action(torch.full((3, 1), 0.5), None)

    assert backend.ctrl_write_count == 0
    np.testing.assert_array_equal(backend.ctrl_targets, initial_ctrl)
    torch.testing.assert_close(backend.dof_vel, initial_velocity)
    torch.testing.assert_close(env.action_terms["ctrl"].sim["ctrl"], torch.ones(3, 1))
    torch.testing.assert_close(env.action_terms["ctrl"].current(), torch.full((3, 1), 0.5))


@pytest.mark.parametrize("compiled", [False, True])
def test_step_event_shares_one_write_crossing_with_action_ctrl(
    compiled: bool, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    # Action ctrl writes and all step-event writes execute through one merged
    # program: a single ctrl crossing per control step even with events. The
    # compiled variant traces the fused pre-physics graph without breaks.
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: (
            compile_torch(fn, backend="eager", fullgraph=True, dynamic=kwargs.get("dynamic")) if compiled else fn
        ),
    )
    cfg = _FakeManagerCfg(events={"noise": _NoiseEventCfg()})
    env = ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    env.reset()
    backend = env.sim
    assert backend.ctrl_write_count == 0

    def check_pending_outputs(actions: torch.Tensor, state) -> None:
        assert backend.ctrl_write_count == 0
        np.testing.assert_allclose(backend.dof_vel, 0.0)
        torch.testing.assert_close(env.action_terms["ctrl"].sim["ctrl"], torch.ones(3, 1))
        torch.testing.assert_close(
            env._runtime._prephysics_writes.buffer("events['noise'].params['output']"), torch.full((3, 1), 3.0)
        )

    with monkeypatch.context() as hooks:
        hooks.setattr(env, "_post_action", check_pending_outputs)
        env.step(torch.full((3, 1), 0.5, dtype=torch.float32))
    # One merged execution pushed both the action route and the event route.
    assert backend.ctrl_write_count == 1
    assert backend.write_count == 1
    np.testing.assert_allclose(backend.dof_vel[:, 0], 3.0)
    np.testing.assert_allclose(backend.ctrl_targets[:, 1], 1.0)
    env.step(torch.zeros(3, 1, dtype=torch.float32))
    assert backend.ctrl_write_count == 2
    assert backend.write_count == 2
    np.testing.assert_allclose(backend.ctrl_targets[:, 1], 0.0)
    np.testing.assert_allclose(backend.dof_vel[:, 0], 3.0)


@dataclass(frozen=True)
class _Pulse(EventRuntime):
    timer: torch.Tensor
    force: torch.Tensor
    resets: torch.Tensor

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        self.timer[env_ids] = env_ids
        self.force[env_ids] = 0
        self.resets[env_ids] += 1

    def update(self, ctx: ManagerContext, env_ids: torch.Tensor, position: torch.Tensor, *, out: torch.Tensor) -> None:
        # Scale each new pulse by the reset count so duplicate resets are observable.
        amplitude = (position[:, 0] - position[:, 1]) * self.resets * 8
        self.force.copy_(torch.where(self.timer == 0, amplitude, self.force * 0.5))
        self.timer.sub_(1)
        out.zero_()
        out[:, 0].copy_(self.force)


@configclass(kw_only=True)
class _PulseCfg(EventCfg):
    reset_mode: EventResetMode

    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            _Pulse(torch.empty(ctx.num_envs, dtype=torch.long), torch.empty(ctx.num_envs), torch.zeros(ctx.num_envs)),
            BodyJointPositionQuery(selection=BodySelector("robot")),
            mode=self.mode,
            reset_mode=self.reset_mode,
            kwargs={"out": LinkExternalWrenchWrite(selection=LinkSelector(entity=None, names="robot"))},
        )


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("reset_mode", ["episode_reset", "sim_reset"])
def test_private_force_pulse_resets_only_selected_rows(
    reset_mode: EventResetMode, compiled: bool, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: (
            compile_torch(fn, backend="eager", fullgraph=True, dynamic=kwargs.get("dynamic")) if compiled else fn
        ),
    )
    cfg = _FakeManagerCfg(events={"pulse": _PulseCfg(mode="step", reset_mode=reset_mode)})
    env = ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    env.reset()

    def step(expected: list[float]) -> None:
        writes = env.sim.write_count
        env.step(torch.zeros(3, 1))
        assert env.sim.write_count == writes + 1
        torch.testing.assert_close(env.sim.wrench[:, 0], torch.tensor(expected, dtype=torch.float32))

    step([8, 0, 0])
    step([4, 8, 0])
    step([2, 4, 8])
    env.reset(torch.empty(0, dtype=torch.long), sim_reset_ids=torch.tensor([0]))
    step([16 if reset_mode == "sim_reset" else 1, 2, 4])
    env.reset(torch.tensor([1]), sim_reset_ids=torch.tensor([1]))
    step([8 if reset_mode == "sim_reset" else 0.5, 0, 2])
    step([4 if reset_mode == "sim_reset" else 0.25, 16, 1])


def test_state_only_step_event_without_prephysics_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    def process_without_controls(self: _CtrlActionTerm, ctx: ManagerContext, actions: torch.Tensor) -> None:
        pass

    monkeypatch.setattr(_CtrlActionTerm, "process", process_without_controls)
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)

    @dataclass(frozen=True)
    class Timer(EventRuntime):
        ticks: torch.Tensor

        def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
            self.ticks[env_ids] = 0

        def update(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
            self.ticks.add_(1)

    @configclass(kw_only=True)
    class TimerCfg(EventCfg):
        def __call__(self, ctx: BuildContext) -> EventTerm:
            return EventTerm(Timer(ticks), mode=self.mode, reset_mode="episode_reset")

    ticks = torch.empty(2)
    cfg = _FakeManagerCfg(actions={"unused": _CtrlActionCfg(actuators=None)}, events={"timer": TimerCfg(mode="step")})
    env = ManagerBasedRLEnv(cfg, num_envs=2, backend="fake-manager")
    env.reset()
    env.step(torch.zeros(2, 1))
    env.reset(torch.tensor([1]))
    env.step(torch.zeros(2, 1))
    torch.testing.assert_close(ticks, torch.tensor([2.0, 1.0]))
    assert env.sim.write_count == 0


def test_post_physics_events_accumulate_fresh_reads_before_command_update(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: (
            compile_torch(fn, backend="eager", fullgraph=True, dynamic=False) if kwargs.get("dynamic") is False else fn
        ),
    )

    @configclass
    class HistoryCfg(SharedDataCfg):
        def __call__(self, ctx: BuildContext) -> torch.Tensor:
            return torch.zeros(ctx.num_envs, 2)

    def sample(ctx: ManagerContext, env_ids: torch.Tensor, *, position: torch.Tensor) -> None:
        assert torch.compiler.is_compiling()
        assert env_ids.shape == ctx.env_id.shape
        ctx.shared["history"].add_(position[env_ids])

    def scale(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        ctx.shared["history"][env_ids] *= 2

    @dataclass(frozen=True)
    class Snapshot(CommandTerm):
        def update(self, ctx: ManagerContext) -> None:
            self.command.copy_(ctx.shared["history"])

        def advance(self, ctx: ManagerContext) -> None:
            pass

        def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
            pass

    @configclass
    class SnapshotCfg(CommandCfg):
        def __call__(self, ctx: BuildContext) -> CommandTerm:
            return Snapshot(torch.zeros(ctx.num_envs, 2))

    def history(ctx: ManagerContext) -> torch.Tensor:
        return ctx.shared["history"]

    cfg = _FakeManagerCfg(
        shared={"history": HistoryCfg()},
        commands={"snapshot": SnapshotCfg()},
        observations={"policy": {"history": FuncObservationCfg(func=history)}},
        events={
            "sample": FuncEventCfg(
                mode="post_physics",
                func=sample,
                params={"position": BodyJointPositionQuery(selection=BodySelector("robot"))},
            ),
            "double": FuncEventCfg(mode="post_physics", func=scale),
        },
    )
    env = ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    env.sim.dof_pos.fill_(1.0)
    env.reset()
    expected = torch.zeros(3, 2)
    torch.testing.assert_close(env.state.obs.policy, expected)
    env.sim.dof_pos.copy_(torch.arange(6).reshape(3, 2))
    for _ in range(2):
        state = env.step(torch.zeros(3, 1))
        expected = 2 * (expected + env.sim.dof_pos)
        torch.testing.assert_close(env.command_terms["snapshot"].command, expected)
        torch.testing.assert_close(state.obs.policy, expected)
        env.reset(torch.tensor([0]), sim_reset_ids=torch.tensor([1]))
        env.compute_observation(env.state)
        torch.testing.assert_close(env.state.obs.policy, expected)


def _functional_velocity_event(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    *,
    writes: Mapping[str, torch.Tensor],
    value: float,
) -> None:
    writes["velocity"].fill_(value)


def _functional_velocity_cfg(joint: str, value: float) -> FuncEventCfg:
    return FuncEventCfg(
        func=_functional_velocity_event,
        mode="step",
        params={
            "writes": {"velocity": JointVelocityWrite(selection=JointSelector(entity=None, names=(joint,)))},
            "value": value,
        },
    )


def test_post_physics_rejects_nested_simulator_writes() -> None:
    event = _functional_velocity_cfg("left", 2.0)
    event.mode = "post_physics"
    with pytest.raises(ValueError, match="post_physics"):
        ManagerBasedRLEnv(_FakeManagerCfg(events={"velocity": event}), backend="fake-manager")


def test_functional_step_events_keep_identical_nested_paths_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    def process_without_controls(self: _CtrlActionTerm, ctx: ManagerContext, actions: torch.Tensor) -> None:
        pass

    monkeypatch.setattr(_CtrlActionTerm, "process", process_without_controls)
    cfg = _FakeManagerCfg(
        actions={"unused": _CtrlActionCfg(actuators=None)},
        events={
            "first": _functional_velocity_cfg("left", 2.0),
            "second": _functional_velocity_cfg("right", 5.0),
        },
    )
    env = ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    env.reset()
    env.step(torch.zeros(3, 1))
    torch.testing.assert_close(env.sim.dof_vel, torch.tensor([[2.0, 5.0]]).expand(3, -1))
    assert env.sim.write_count == 1
    assert env.sim.ctrl_write_count == 0


def test_functional_step_event_duplicate_physical_routes_reach_backend_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compile_writes = _FakeWriteCompiler.compile
    checked_routes = []

    def reject_duplicate_routes(self, writes, *, reset: bool = False, forward_kinematics: bool = True) -> WriteProgram:
        if not reset:
            compiler = Mock(spec=SimWriteCompiler)
            compiler.entity_map = self._backend.entity_map
            routes = []
            for key, write in writes.items():
                if isinstance(write, JointVelocityWrite):
                    write.compile_with(compiler, key)
                    routes.append(compiler.compile_joint_velocity.call_args.args[1])
            checked_routes.extend(routes)
            if len(routes) != len(set(routes)):
                raise ValueError("backend duplicate step route")
        return compile_writes(self, writes, reset=reset, forward_kinematics=forward_kinematics)

    monkeypatch.setattr(_FakeWriteCompiler, "compile", reject_duplicate_routes)
    cfg = _FakeManagerCfg(
        actions={"unused": _CtrlActionCfg(actuators=None)},
        events={
            "first": _functional_velocity_cfg("left", 2.0),
            "second": _functional_velocity_cfg("left", 5.0),
        },
    )
    with pytest.raises(ValueError, match="backend duplicate step route"):
        ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    assert checked_routes == [("left",), ("left",)]


@dataclass(frozen=True)
class _MetricFrameCommand(CommandTerm):
    def update(self, ctx: ManagerContext) -> None:
        pass

    def advance(self, ctx: ManagerContext) -> None:
        self.command.add_(100.0)

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        self.command[env_ids] = 0.0


@configclass
class _MetricFrameCfg(CommandCfg):
    def __call__(self, ctx: BuildContext) -> CommandTerm:
        return _MetricFrameCommand(torch.zeros(ctx.num_envs, 1))


def _metric_frame(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["frame"].command[:, 0].clone()


def _lane_metric(ctx: ManagerContext) -> torch.Tensor:
    return ctx.env_id.to(torch.float32) + 1.0


def _selected_metric_termination(ctx: ManagerContext) -> torch.Tensor:
    return (ctx.env_id == 0) | (ctx.env_id == 2)


@pytest.mark.parametrize("metric_name", ["step/frame", "episode/frame"])
def test_independent_metric_exports_reject_command_metric_name_collisions(metric_name: str) -> None:
    @dataclass(frozen=True)
    class MeasuredFrameCommand(_MetricFrameCommand):
        measured: torch.Tensor = metric(name=metric_name)

    class MeasuredFrameCfg(CommandCfg):
        def __call__(self, ctx: BuildContext) -> CommandTerm:
            return MeasuredFrameCommand(torch.zeros(ctx.num_envs, 1))

    cfg = _FakeManagerCfg(
        commands={"frame": MeasuredFrameCfg()},
        metrics={"frame": FuncMetricCfg(func=_metric_frame)},
    )
    with pytest.raises(ValueError, match=f"Duplicate metric name: {metric_name!r}"):
        ManagerBasedRLEnv(cfg, num_envs=2, backend="fake-manager")


@pytest.mark.parametrize("termination_name", ["step/frame", "episode/frame"])
def test_termination_names_cannot_shadow_metric_display_names(termination_name: str) -> None:
    cfg = _FakeManagerCfg(
        metrics={"frame": FuncMetricCfg(func=_lane_metric)},
        terminations={termination_name: FuncTerminationCfg(func=_selected_metric_termination)},
    )
    with pytest.raises(ValueError, match=f"Duplicate metric name: {termination_name!r}"):
        ManagerBasedRLEnv(cfg, num_envs=2, backend="fake-manager")


def test_metric_names_with_sum_and_count_suffixes_are_independent() -> None:
    names = ("contacts", "contacts/sum", "contacts/count")
    cfg = _FakeManagerCfg(metrics={name: FuncMetricCfg(func=_lane_metric) for name in names})
    env = ManagerBasedRLEnv(cfg, num_envs=2, backend="fake-manager")
    env.step(torch.zeros(2, 1))
    env.reset(torch.tensor([1, 0]))
    state = env.state
    assert set(state.episode_metrics) == set(names)
    for name in names:
        torch.testing.assert_close(state.episode_metrics[name].total, torch.tensor([1.0, 2.0], dtype=torch.float64))
        torch.testing.assert_close(state.episode_metrics[name].count, torch.ones(2, dtype=torch.int64))
        assert state.process_metrics()[f"step/{name}"] == 1.5


@pytest.mark.parametrize("compiled", [False, True])
def test_metric_pipeline_binds_shared_queries_and_reads_frame_before_advance(
    compiled: bool, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: compile_torch(fn, **kwargs, backend="eager", fullgraph=True) if compiled else fn,
    )
    query = BodyJointPositionQuery(selection=BodySelector("robot"))
    cfg = _FakeManagerCfg(
        commands={"frame": _MetricFrameCfg()},
        metrics={
            "position": FuncMetricCfg(func=_position_score, params={"position": query, "scale": 2.0, "bias": 1.0}),
            "frame": FuncMetricCfg(func=_metric_frame, reduce="last"),
        },
    )
    env = ManagerBasedRLEnv(cfg, num_envs=3, backend="fake-manager")
    env.reset()
    step_view = env.state.metrics["step/frame"]
    for frame in (0.0, 100.0):
        env.step(torch.zeros(3, 1))
        np.testing.assert_allclose(env.state.metrics["step/position"], env.sim.dof_pos[:, 0] * 2.0 + 1.0)
        np.testing.assert_allclose(step_view, np.full(3, frame))
        torch.testing.assert_close(env.command_terms["frame"].command, torch.full((3, 1), frame + 100.0))
    assert env.state.metrics["step/frame"] is step_view
    assert len(env._runtime._sim_reads.keys) == 1
    assert env._runtime._sim_reads.query(env._runtime._term_query_keys[query]) == query
    env.reset(torch.tensor([2, 0]))
    assert set(env.state.metrics) == {"never", "step/position", "step/frame"}
    state = env.state
    torch.testing.assert_close(
        state.episode_metrics["frame"].total, torch.tensor([100.0, 0.0, 100.0], dtype=torch.float64)
    )
    torch.testing.assert_close(state.episode_metrics["frame"].count, torch.tensor([1, 0, 1]))
    assert state.process_metrics()["step/frame"] == pytest.approx(100.0)


def test_metric_model_query_defaults_are_collected_before_compilation_and_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gain_query = ActuatorKpQuery()
    gain = torch.tensor([2.0, 5.0])
    compile_model = _FakeBackend._compile_model

    def compile_metric_queries(self: _FakeBackend, queries: Iterable[ModelQuery]) -> SimModel:
        assert gain_query in queries
        model = compile_model(self, queries)
        model.query_values[gain_query] = gain
        return model

    def score(ctx: ManagerContext, gains: torch.Tensor = gain_query) -> torch.Tensor:
        return gains.sum().expand(ctx.env_id.shape[0])

    monkeypatch.setattr(_FakeBackend, "_compile_model", compile_metric_queries)
    env = ManagerBasedRLEnv(
        _FakeManagerCfg(metrics={"gain": FuncMetricCfg(func=score)}), num_envs=3, backend="fake-manager"
    )
    env.step(torch.zeros(3, 1))
    np.testing.assert_allclose(env.state.metrics["step/gain"], np.full(3, 7.0))
    env.reset(torch.tensor([2, 0]))
    ended = env.state.episode_metrics["gain"]
    torch.testing.assert_close(ended.total, torch.tensor([7.0, 0.0, 7.0], dtype=torch.float64))
    torch.testing.assert_close(ended.count, torch.tensor([1, 0, 1]))


def test_metric_auto_episode_reset_and_sim_only_reset_have_distinct_lifetimes() -> None:
    cfg = _FakeManagerCfg(
        metrics={"lane": FuncMetricCfg(func=_lane_metric, reduce="sum")},
        terminations={"selected": FuncTerminationCfg(func=_selected_metric_termination)},
    )
    env = ManagerBasedRLEnv(cfg, num_envs=4, backend="fake-manager")
    env.reset()
    assert set(env.state.metrics) == {"selected", "step/lane"}
    ended = env.state.episode_metrics["lane"]
    assert ended.count.tolist() == [0, 0, 0, 0]
    first = env.step(torch.zeros(4, 1))
    assert first.terminated.tolist() == [True, False, True, False]
    assert first.episode_metrics["lane"] is ended
    assert ended.total.tolist() == [1.0, 0.0, 3.0, 0.0]
    assert ended.count.tolist() == [1, 0, 1, 0]
    # Gauges stay independent and reading them does not drain episode outputs.
    processed = first.process_metrics()
    assert processed["step/lane"] == pytest.approx(2.5)
    assert "episode/lane" not in processed
    assert first.process_metrics() == processed
    env.reset(torch.empty(0, dtype=torch.long), sim_reset_ids=torch.tensor([3, 1]))
    assert ended.count.tolist() == [1, 0, 1, 0]
    env.step(torch.zeros(4, 1))
    # The previous step is not retained inside the environment.
    assert ended.total.tolist() == [1.0, 0.0, 3.0, 0.0]
    env.reset(torch.tensor([3, 1]))
    # Unfinished lanes kept both samples across their simulator-only reset.
    assert ended.total.tolist() == [1.0, 4.0, 3.0, 8.0]
    assert ended.count.tolist() == [1, 1, 1, 1]
    env.reset(torch.tensor([3, 1]))
    assert ended.count.tolist() == [1, 1, 1, 1]
    np.testing.assert_allclose(env.state.metrics["step/lane"], [1.0, 2.0, 3.0, 4.0])
    env.step(torch.zeros(4, 1))
    assert ended.total.tolist() == [1.0, 0.0, 3.0, 0.0]
    assert ended.count.tolist() == [1, 0, 1, 0]


def test_metric_reinitialize_finishes_current_episodes_and_reuses_output_buffers() -> None:
    env = ManagerBasedRLEnv(
        _FakeManagerCfg(metrics={"lane": FuncMetricCfg(func=_lane_metric, reduce="sum")}),
        num_envs=2,
        backend="fake-manager",
    )
    initial = env.reset()
    ended = initial.episode_metrics["lane"]
    assert ended.count.tolist() == [0, 0]
    env.step(torch.zeros(2, 1))
    restarted = env.reset()
    assert restarted.episode_metrics["lane"] is ended
    assert ended.total.tolist() == [1.0, 2.0]
    assert ended.count.tolist() == [1, 1]
    env.reset()
    assert ended.count.tolist() == [0, 0]


def test_task_frontend_import_is_independent_of_rl_and_motrixsim() -> None:
    code = """
import sys
import motrix_env_core.control
import motrix_env_core.manager.env
assert "motrixsim" not in sys.modules
assert "motrix_env_core.rl" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def _task_cfg() -> _FakeManagerCfg:
    return _FakeManagerCfg(
        observations={"sensor": {"sum": _PositionSumCfg(history_length=2)}, "truth": _FakePolicyObsCfg()},
        rewards={},
        terminations={},
    )


def test_task_control_samples_once_and_preserves_history_across_sim_reset() -> None:
    def request_reset(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        ctx.sim_reset_requested[1, 0] = True

    cfg = _task_cfg()
    cfg.events = {"request": FuncEventCfg(mode="post_physics", func=request_reset)}
    env = ManagerBasedEnv(cfg, num_envs=3, backend="fake-manager")

    class Feedback:
        memory = torch.zeros(3, 1)

        def reset(self, obs: EnvObs, env_ids: torch.Tensor | None = None) -> None:
            assert set(obs.groups) == {"sensor"}
            if env_ids is None:
                self.memory.zero_()
            else:
                self.memory.index_fill_(0, env_ids, 0)

        def act(self, obs: EnvObs) -> torch.Tensor:
            assert set(obs.groups) == {"sensor"}
            return self.memory.add_(0.25)

    controller = Feedback()
    loop = ControlLoop(env, controller, control_groups=("sensor",))
    first = loop.reset()
    initial = torch.tensor([[1.5], [2.5], [3.5]])
    torch.testing.assert_close(first["sensor"], initial.expand(3, 2))
    before = first["truth"][:, 0].clone()
    obs = loop.step()
    distance = 0.25 * cfg.sim_substeps
    torch.testing.assert_close(obs["truth"][:, 0] - before, torch.tensor([distance, 0.0, distance]))
    torch.testing.assert_close(obs["sensor"][1], torch.tensor([2.5, 3.0]))
    obs = loop.reset(torch.tensor([2], dtype=torch.int32))
    assert obs["sensor"].shape == (3, 2)
    torch.testing.assert_close(obs["sensor"][2], torch.tensor([3.5, 3.5]))
    assert controller.memory.flatten().tolist() == [0.25, 0.25, 0.0]


@pytest.mark.parametrize(("ctrl_dt", "error"), [(0.002, "sim.dt must be less than"), (0.012, "integer multiple")])
def test_control_requires_whole_physics_steps(ctrl_dt: float, error: str) -> None:
    cfg = _task_cfg()
    cfg.sim.dt = 0.005
    cfg.ctrl_dt = ctrl_dt
    with pytest.raises(ValueError, match=error):
        ManagerBasedEnv(cfg, backend="fake-manager")


def test_task_failure_requires_full_reset_before_continuing() -> None:
    env = ManagerBasedEnv(_task_cfg(), num_envs=3, backend="fake-manager")
    controller = PolicyController(lambda x: torch.zeros_like(x[:, :1]), group="sensor")
    loop = ControlLoop(env, controller, control_groups=("sensor",))
    loop.reset()
    env.sim.status_codes[2] = 9
    with pytest.raises(RuntimeError, match=r"rows \[2\] with codes \[9\]"):
        loop.step()
    assert env.common_steps.item() == 0
    with pytest.raises(RuntimeError, match="reset"):
        loop.step()
    with pytest.raises(RuntimeError, match="reset"):
        loop.reset(torch.tensor([2]))
    env.sim.status_codes.zero_()
    loop.reset()
    assert set(loop.step().groups) == {"sensor", "truth"}
    assert env.common_steps.item() == 1


def test_task_rejects_episode_terms_and_rl_only_callbacks_before_execution() -> None:
    with pytest.raises(ValueError, match=r"rewards\..*ManagerBasedRLEnv"):
        ManagerBasedEnv(_FakeManagerCfg(), backend="fake-manager")

    def episode_clock(ctx: RLManagerContext) -> torch.Tensor:
        return ctx.episode_steps[:, None].float()

    cfg = _task_cfg()
    cfg.observations["sensor"]["clock"] = FuncObservationCfg(func=episode_clock)
    with pytest.raises(TypeError, match=r"observations.sensor.clock.*RLManagerContext"):
        ManagerBasedEnv(cfg, backend="fake-manager")
