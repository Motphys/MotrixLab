# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Single-joint Manager task with simulator-free analytic TaskMDP heads.

The small CPU backend implements real Manager read arenas, control writes and
row-scoped reset writes; it does not depend on an installed physics engine.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import gymnasium as gym
import torch
from motrix_rl_supermimic.env import SuperMimicEnv, SuperMimicEnvCfg
from motrix_rl_supermimic.imagination import ImaginationCfg, ImaginationTerm
from motrix_rl_supermimic.reference_command import ReferenceCommand
from motrix_rl_supermimic.world_state import EuclideanState, StateTerm, StateTermCfg

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.commands import CommandCfg, CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventTerm, ManagerEventsCfg
from motrix_env_core.manager.observations import ManagerObservationGroupCfg, ObservationTermCfg, ObsTerm
from motrix_env_core.rl.manager.rewards import RewardTerm, RewardTermCfg
from motrix_env_core.rl.manager.terminations import FuncTerminationCfg, TerminationTerm, TerminationTermCfg, time_out
from motrix_env_core.sim.backend import RenderConfig, SimBackend
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import ModelQuery, SimModel
from motrix_env_core.sim.read import DofPositionQuery, DofVelocityQuery, ReadProgram, SimDataQuery
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import CtrlTargetsWrite, JointPositionWrite, JointVelocityWrite, SimWrite, WriteProgram

TARGETS = (0.0, 0.5, -0.5, 1.0)
POSITION = DofPositionQuery()
VELOCITY = DofVelocityQuery()


@dataclass(frozen=True, slots=True)
class ToyReference:
    frame: torch.Tensor
    context: torch.Tensor


def _policy_term(ctx: ManagerContext, theta: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    return torch.cat((theta.sin(), theta.cos(), velocity, ctx.actions["velocity"].current()), -1)


def _value_term(
    ctx: ManagerContext, theta: torch.Tensor, velocity: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    target = targets[ctx.commands["reference"].frame % len(TARGETS)][:, None]
    return torch.cat((theta, velocity, target - theta), -1)


def _reward_term(ctx: ManagerContext, position: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    action = ctx.actions["velocity"]
    target = targets[ctx.commands["reference"].frame % len(TARGETS)]
    error = (target - position[:, 0]).square()
    rate = (action.current() - action.previous()).square().sum(-1)
    return (torch.exp(-error / 0.25) - 0.1 * rate) / ctx.dt


def _soft_term(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(position[:, 0].abs() - 1.5)


def _goal(frame: torch.Tensor, horizon: int, targets: torch.Tensor) -> torch.Tensor:
    return targets[frame % len(TARGETS)][:, None].expand(-1, horizon)


def _noise(value: torch.Tensor) -> torch.Tensor:
    return value + torch.randn_like(value) * 1e-4


@dataclass(kw_only=True)
class ToyImaginationTerm(ImaginationTerm):
    def initial_state(self, frame: torch.Tensor) -> torch.Tensor:
        return frame.new_zeros((frame.numel(), 2), dtype=torch.float32)

    def goals(self, frame: torch.Tensor) -> torch.Tensor:
        return frame.new_empty((frame.numel(), 0), dtype=torch.float32)

    def valid_starts(self, frame: torch.Tensor, horizon: int) -> torch.Tensor:
        return torch.ones_like(frame, dtype=torch.bool)


@configclass
class ToyImaginationCfg(ImaginationCfg):
    def __call__(self, ctx: BuildContext) -> ToyImaginationTerm:
        return ToyImaginationTerm()


def _flat_state(position: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    return torch.cat((position, velocity), -1)


class ToyJointState(EuclideanState):
    def views(self, state: torch.Tensor) -> Mapping[SimDataQuery, torch.Tensor]:
        return {POSITION: state[..., 0:1], VELOCITY: state[..., 1:2]}


@configclass
class ToyWorldStateCfg(StateTermCfg):
    def __call__(self, ctx: BuildContext) -> StateTerm:
        return StateTerm(_flat_state, POSITION, VELOCITY, representation=ToyJointState(size=2))


class _ToyReads(ReadProgram):
    def __init__(self, backend: _ToyBackend, queries: Mapping[str, SimDataQuery]) -> None:
        self.backend = backend
        self.queries = dict(queries)
        query_views = {query: torch.zeros_like(backend.position) for query in queries.values()}
        self.views = {key: query_views[query] for key, query in queries.items()}
        for query in queries.values():
            if not isinstance(query, (DofPositionQuery, DofVelocityQuery)):
                raise ValueError(f"Unsupported Manager toy read: {query!r}")

    @property
    def arena_bytes(self) -> int:
        return sum(view.numel() * view.element_size() for view in self.views.values())

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self.queries)

    def query(self, key: str) -> SimDataQuery:
        return self.queries[key]

    def view(self, key: str) -> torch.Tensor:
        return self.views[key]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        rows = slice(None) if env_ids is None else env_ids
        for key, query in self.queries.items():
            source = self.backend.position if isinstance(query, DofPositionQuery) else self.backend.velocity
            self.views[key][rows] = source[rows]


class _ToyWrites(WriteProgram):
    def __init__(self, backend: _ToyBackend, writes: Mapping[str, SimWrite], reset: bool) -> None:
        self.backend = backend
        self.reset = reset
        self.buffers: dict[str, torch.Tensor] = {}
        self.targets: dict[str, torch.Tensor] = {}
        for key, write in writes.items():
            if not isinstance(write, (CtrlTargetsWrite, JointPositionWrite, JointVelocityWrite)):
                raise ValueError(f"Unsupported Manager toy write: {write!r}")
            if write.selection.resolve(backend.entity_map) != ("joint",):
                raise ValueError(f"Unsupported Manager toy write: {write!r}")
            target = backend.position if isinstance(write, JointPositionWrite) else backend.velocity
            self.targets[key] = target
            self.buffers[key] = torch.zeros_like(target)

    def buffer(self, name: str) -> torch.Tensor:
        return self.buffers[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        rows = slice(None) if env_ids is None else env_ids
        if self.reset:
            self.backend.position[rows] = 0.0
            self.backend.velocity[rows] = 0.0
            self.backend.reset_rows.append(torch.arange(self.backend.position.shape[0])[rows].clone())
        for key, buffer in self.buffers.items():
            self.targets[key][rows] = buffer[rows]


class _ToyBackend(SimBackend):
    name = "supermimic-toy-sim"

    def __init__(self, scene: SceneCfg, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None) -> None:
        super().__init__(scene, sim, num_envs, render=render)
        self.position = torch.zeros(num_envs, 1)
        self.velocity = torch.zeros(num_envs, 1)
        self.reset_rows: list[torch.Tensor] = []
        self._entity_map = SceneEntityMap(
            entities={"robot": EntityNames(joints={"joint": "joint"}, actuators={"joint": "joint"})},
            actuator_names=("joint",),
        )

    @property
    def entity_map(self) -> SceneEntityMap:
        return self._entity_map

    @property
    def num_dof_pos(self) -> int:
        return 1

    @property
    def num_dof_vel(self) -> int:
        return 1

    @property
    def num_actuators(self) -> int:
        return 1

    def _compile_model(self, queries: Iterable[ModelQuery]) -> SimModel:
        if tuple(queries):
            raise ValueError("Manager toy has no model queries")
        return SimModel(entity_map=self.entity_map, query_values={})

    def _compile_reads(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        return _ToyReads(self, queries)

    def _compile_writes(
        self, writes: Mapping[str, SimWrite], *, reset: bool, reset_overrides: bool, forward_kinematics: bool
    ) -> WriteProgram:
        return _ToyWrites(self, writes, reset)

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        self.position.add_(self.velocity * substeps)
        if result is not None:
            result.zero_()


@dataclass(frozen=True)
class _VelocityAction(ActionTerm):
    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        self.sim["ctrl"].copy_(actions)


@configclass(kw_only=True)
class _VelocityActionCfg(ActionCfg):
    @property
    def simbinding(self) -> dict[str, SimWrite]:
        return {"ctrl": CtrlTargetsWrite(selection=self.actuators)}

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, (1,))

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        return _VelocityAction()


@dataclass(frozen=True, slots=True)
class _ToyCommand(ReferenceCommand):
    context: torch.Tensor
    targets: torch.Tensor

    def update(self, ctx: ManagerContext) -> None:
        # Evaluate endpoint rewards at the advanced reference frame.
        self.frame.copy_((self.frame + 1) % len(TARGETS))
        self.command.copy_(self.targets[self.frame].unsqueeze(-1))

    def advance(self, ctx: ManagerContext) -> None:
        pass

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        self.frame[env_ids] = torch.where(episode_reset, 0, self.frame[env_ids])
        self.context[env_ids] = 0.0
        self.command[env_ids] = self.targets[self.frame[env_ids]].unsqueeze(-1)


@configclass(kw_only=True)
class _ToyCommandCfg(CommandCfg):
    def __call__(self, ctx: BuildContext) -> CommandTerm:
        n = ctx.num_envs
        targets = torch.tensor(TARGETS)
        return _ToyCommand(
            command=torch.zeros(n, 1),
            frame=torch.zeros(n, dtype=torch.long),
            context=torch.zeros(n, 0),
            targets=targets,
        )


@configclass(kw_only=True)
class _ToyObservationCfg(ObservationTermCfg):
    critic: bool = False
    add_noise: bool = True

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        reference = ctx.commands["reference"]
        if not isinstance(reference, _ToyCommand):
            raise TypeError("Toy observations require a toy reference command")
        if self.critic:
            return ObsTerm(_value_term, DofPositionQuery(), DofVelocityQuery(), reference.targets)
        if not self.add_noise:
            return ObsTerm(_policy_term, DofPositionQuery(), DofVelocityQuery())

        def observe(ctx: ManagerContext, position: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
            return _noise(_policy_term(ctx, position, velocity))

        return ObsTerm(observe, DofPositionQuery(), DofVelocityQuery())


def _goal_term(ctx: ManagerContext, horizon: int, targets: torch.Tensor) -> torch.Tensor:
    return _goal(ctx.commands["reference"].frame, horizon, targets)


@configclass(kw_only=True)
class _ToyGoalCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        reference = ctx.commands["reference"]
        if not isinstance(reference, _ToyCommand):
            raise TypeError("Toy goals require a toy reference command")
        return ObsTerm(_goal_term, ctx.cfg.goal_frames, reference.targets)


@configclass(kw_only=True)
class _ToyRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        reference = ctx.commands["reference"]
        if not isinstance(reference, _ToyCommand):
            raise TypeError("Toy reward requires a toy reference command")
        return RewardTerm(_reward_term, DofPositionQuery(), reference.targets)


def _terminated(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
    return position[:, 0].abs() > 2.0


@configclass(kw_only=True)
class _ToyTerminationCfg(TerminationTermCfg):
    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(_terminated, DofPositionQuery())


@configclass
class _ToyResetCfg(EventCfg):
    mode: str = "sim_reset"

    def __call__(self, ctx: BuildContext) -> EventTerm:
        def reset(ctx: ManagerContext, env_ids: torch.Tensor, position: torch.Tensor, velocity: torch.Tensor) -> None:
            position.zero_()
            velocity.zero_()

        joint = JointSelector(names=("joint",))
        return EventTerm(reset, JointPositionWrite(joint), JointVelocityWrite(joint), mode=self.mode)


@configclass
class _ToyEventsCfg(ManagerEventsCfg):
    state: EventCfg = _ToyResetCfg()


@configclass(kw_only=True)
class _ToySoftCfg(TerminationTermCfg):
    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(_soft_term, DofPositionQuery())


@configclass
class _ToyPolicyGroupCfg(ManagerObservationGroupCfg):
    history_length: int = 2
    terms: dict[str, ObservationTermCfg] = {
        "task": _ToyObservationCfg(),
    }


@configclass
class ToyEnvCfg(SuperMimicEnvCfg):
    backend: str | None = _ToyBackend.name
    scene: SceneCfg = SceneCfg()
    events: _ToyEventsCfg = _ToyEventsCfg()
    world_model_state: dict[str, StateTermCfg] = {"joint": ToyWorldStateCfg()}
    imagination: ToyImaginationCfg = ToyImaginationCfg()
    soft_termination: TerminationTermCfg = _ToySoftCfg()

    def __post_init__(self) -> None:
        self.commands = {"reference": _ToyCommandCfg()}
        self.actions = {"velocity": _VelocityActionCfg()}
        self.observations = {
            "policy": _ToyPolicyGroupCfg(),
            "value": {"task": _ToyObservationCfg(critic=True)},
            "goal": {"reference": _ToyGoalCfg()},
        }
        self.rewards = {"task": _ToyRewardCfg(weight=1.0)}
        self.terminations = {
            "limit": _ToyTerminationCfg(),
            "time_out": FuncTerminationCfg(func=time_out, time_out=True),
        }


def _training_env_cfg() -> ToyEnvCfg:
    # Bound smoke-test episodes independently of policy-dependent termination.
    return ToyEnvCfg(max_episode_seconds=0.08)


_registered = False


def register() -> None:
    """Register the CPU backend and Manager task exactly once."""
    global _registered
    if not _registered:
        from motrix_env_core.sim.registry import register_sim_backend

        register_sim_backend(_ToyBackend.name, lambda: _ToyBackend)
        registry.envcfg("supermimic-toy")(ToyEnvCfg)
        registry.env("supermimic-toy")(SuperMimicEnv)
        registry.envcfg("supermimic-toy-training")(_training_env_cfg)
        registry.env("supermimic-toy-training")(SuperMimicEnv)
        _registered = True
