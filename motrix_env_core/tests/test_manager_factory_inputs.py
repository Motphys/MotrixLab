# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Direct command construction and numerical model-input boundary contracts."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import pytest
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import (
    ActionCfg,
    ActionManager,
    ActionTerm,
    build_action,
    collect_action_simbindings,
)
from motrix_env_core.manager.commands import CommandCfg, CommandManager, CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.metrics import metric
from motrix_env_core.manager.runtime import _collect_model_queries
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.resolver import RLManagerTermResolver
from motrix_env_core.rl.manager.rewards import FuncRewardCfg, RewardTerm, create_reward_terms
from motrix_env_core.sim.model import ActuatorKpQuery, SimModelDeclaration
from motrix_env_core.sim.read import DofPositionQuery, SimDataQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.write import CtrlTargetsWrite


@dataclass(frozen=True)
class TensorInput(SimModelDeclaration[torch.Tensor]):
    def resolve(self, model, *, context: str) -> torch.Tensor:
        return torch.ones(2)


@dataclass(frozen=True)
class KernelCarrier:
    values: torch.Tensor


@pytest.mark.parametrize("source", ["action", "event", "reward", "all"])
def test_precompile_collects_action_and_functional_dependencies(source: str) -> None:
    class DeferredCommandCfg(CommandCfg):
        def __call__(self, ctx: BuildContext) -> CommandTerm:
            raise AssertionError("Dependency collection must not execute command factories")

    def dispatch(ctx: ManagerContext, data: torch.Tensor) -> torch.Tensor:
        return data

    def event(ctx: ManagerContext, env_ids: torch.Tensor, data: Mapping[str, torch.Tensor]) -> None:
        raise AssertionError("Dependency collection must not execute numerical terms")

    cfg = ManagerBasedRLEnvCfg(
        commands={"deferred": DeferredCommandCfg()},
        actions={"typed": _InputActionCfg()} if source in ("action", "all") else {},
        events={
            "functional": FuncEventCfg(func=event, mode="sim_reset", params={"data": {"values": ActuatorKpQuery()}})
        }
        if source in ("event", "all")
        else {},
        rewards={"functional": FuncRewardCfg(func=dispatch, weight=1.0, params={"data": ActuatorKpQuery()})}
        if source in ("reward", "all")
        else {},
    )
    snapshot = {
        name: collect_action_simbindings(action, context=f"action.{name}") for name, action in cfg.action_cfgs().items()
    }
    assert _collect_model_queries(cfg, snapshot) == (ActuatorKpQuery(),)


@dataclass(frozen=True)
class ConstructedCommand(CommandTerm):
    def update(self, ctx: ManagerContext) -> None:
        pass

    def advance(self, ctx: ManagerContext) -> None:
        pass

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        pass


@dataclass(frozen=True)
class _InputAction(ActionTerm):
    gain: torch.Tensor

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        pass


@configclass
class _InputActionCfg(ActionCfg):
    actuators: ActuatorSelector | None = None
    declaration: SimModelDeclaration = ActuatorKpQuery()

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration]:
        return {"gain": self.declaration}

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, (model["gain"].numel(),))

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        return _InputAction(model["gain"])


def test_action_config_queries_are_collected_without_running_factories() -> None:
    class DeferredActionCfg(_InputActionCfg):
        def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
            raise AssertionError("Dependency collection must not build action spaces")

        def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
            raise AssertionError("Dependency collection must not execute action factories")

    cfg = ManagerBasedRLEnvCfg(actions={"injected": DeferredActionCfg()})
    snapshot = {
        name: collect_action_simbindings(action, context=f"action.{name}") for name, action in cfg.action_cfgs().items()
    }
    assert _collect_model_queries(cfg, snapshot) == (ActuatorKpQuery(),)


def test_action_simbindings_copy_config_declarations_before_factory_mutation() -> None:
    declaration = TensorInput()
    declarations = {"gain": declaration}

    class SnapshotCfg(_InputActionCfg):
        @property
        def simbinding(self) -> dict[str, SimModelDeclaration]:
            return declarations

        def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
            declarations.clear()
            return super().__call__(ctx, model=model)

    cfg = SnapshotCfg()
    inputs = collect_action_simbindings(cfg, context="action.snapshot")
    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, num_envs=2, seed=1)
    model = {"gain": torch.ones(2)}
    space = cfg.action_space(model=model)
    build_action(cfg, ctx, model=model, name="snapshot", space=space)
    assert declarations == {}
    assert inputs == {"gain": declaration}


def test_action_simbindings_default_to_empty_declarations() -> None:
    class UnboundCfg(ActionCfg):
        def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
            raise AssertionError("Dependency collection must not build action spaces")

        def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
            raise AssertionError("Declaration collection must not build actions")

    assert collect_action_simbindings(UnboundCfg(), context="action.unbound") == {}


def test_action_simbindings_reject_invalid_leaf_with_declaration_path() -> None:
    cfg = _InputActionCfg(declaration=torch.ones(2))
    with pytest.raises(TypeError, match=r"action.invalid.gain"):
        collect_action_simbindings(cfg, context="action.invalid")


def test_action_simbindings_bind_named_shared_tensor_and_construct_each_runtime_once() -> None:
    declaration = TensorInput()
    expected = torch.ones(2)
    ctx = BuildContext(
        cfg=ManagerBasedRLEnvCfg(),
        actions={},
        commands={},
        num_envs=3,
        seed=1,
    )
    built: list[ActionTerm] = []

    class CountingCfg(_InputActionCfg):
        def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
            assert model["gain"] is expected
            return super().action_space(model=model)

        def __call__(self, context: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
            assert context is ctx
            term = super().__call__(context, model=model)
            built.append(term)
            return term

    cfg = CountingCfg(declaration=declaration)
    cfgs = {"first": cfg, "second": cfg}
    sim_model_params = {name: {"gain": expected} for name in cfgs}
    manager = ActionManager(cfgs, ctx, (), sim_model_params)
    terms = manager.terms
    assert built == list(terms.values())
    assert terms["first"].gain is expected
    assert terms["second"].gain is expected
    assert terms["first"].raw_history.action_queue.data_ptr() != terms["second"].raw_history.action_queue.data_ptr()


def test_build_action_rejects_host_data_before_publication() -> None:
    @dataclass(frozen=True)
    class InvalidAction(ActionTerm):
        label: str

        def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
            pass

    class InvalidCfg(ActionCfg):
        def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
            return gym.spaces.Box(-1.0, 1.0, (1,))

        def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
            return InvalidAction("host-only")

    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, num_envs=2, seed=1)
    cfg = InvalidCfg()
    space = cfg.action_space(model={})
    with pytest.raises(TypeError, match=r"action\.invalid.*label"):
        build_action(cfg, ctx, model={}, name="invalid", space=space)


def test_reward_manager_construction_preserves_functional_model_input() -> None:
    declaration = TensorInput()
    expected = torch.ones(2)
    ctx = BuildContext(
        cfg=ManagerBasedRLEnvCfg(),
        actions={},
        commands={},
        num_envs=2,
        seed=1,
    )

    def dispatch(ctx: ManagerContext, values: torch.Tensor) -> torch.Tensor:
        return values

    terms = create_reward_terms(
        {"injected": FuncRewardCfg(func=dispatch, weight=1.0, params={"values": declaration})}, ctx
    )
    assert terms["injected"].kwargs["values"] is declaration
    call = RLManagerTermResolver(sim_model_params={declaration: expected}).resolve_reward("injected", terms["injected"])
    assert call.kwargs["values"].value is expected


def test_command_config_constructs_runtime_directly() -> None:
    expected = ConstructedCommand(torch.ones(7, 2))

    class DirectCfg(CommandCfg):
        def __call__(self, ctx: BuildContext) -> CommandTerm:
            assert ctx.num_envs == 7
            return expected

    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, num_envs=7, seed=1)
    assert CommandManager({"direct": DirectCfg()}, ctx, 7).terms["direct"] is expected


def test_command_snapshot_precedes_factory_and_metrics_preserve_borrowed_sim_mapping() -> None:
    query = DofPositionQuery()
    declarations = {"position": query}
    borrowed = torch.ones(2, 1)
    sim = {"position": borrowed}

    @dataclass(frozen=True)
    class MeasuredCommand(ConstructedCommand):
        distance: torch.Tensor = metric()

    created: list[MeasuredCommand] = []

    class SnapshotCfg(CommandCfg):
        @property
        def simbinding(self) -> dict[str, SimDataQuery]:
            return declarations

        def __call__(self, ctx: BuildContext) -> CommandTerm:
            declarations.clear()
            term = MeasuredCommand(torch.zeros(ctx.num_envs, 1), sim=sim)
            created.append(term)
            return term

    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, num_envs=2, seed=1)
    manager = CommandManager({"live": SnapshotCfg()}, ctx, 2)
    term = manager.terms["live"]
    assert manager.simbindings["live"] == {"position": query}
    assert term is not created[0]  # The metric placeholder requires reconstruction.
    assert term.sim is created[0].sim is sim
    assert term.sim["position"] is borrowed
    borrowed.add_(2)
    torch.testing.assert_close(term.sim["position"], torch.full((2, 1), 3.0))
    assert manager.metrics["distance"] is term.distance


@pytest.mark.parametrize(
    "declaration", [TensorInput(), CtrlTargetsWrite(selection=ActuatorSelector(entity=None)), torch.ones(1)]
)
def test_command_queries_reject_non_live_declarations_with_path(declaration: Any) -> None:
    class InvalidReadCfg(CommandCfg):
        @property
        def simbinding(self) -> dict[str, SimDataQuery]:
            return {"position": declaration}

        def __call__(self, ctx: BuildContext) -> CommandTerm:
            raise AssertionError("Invalid declarations must fail before construction")

    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, num_envs=2, seed=1)
    with pytest.raises(TypeError, match=r"command\.invalid\.position.*SimDataQuery"):
        CommandManager({"invalid": InvalidReadCfg()}, ctx, 2)


def test_command_factory_requires_command_runtime() -> None:
    class InvalidCfg(CommandCfg):
        def __call__(self, ctx: BuildContext) -> KernelCarrier:
            return KernelCarrier(torch.ones(ctx.num_envs, 2))

    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, num_envs=2, seed=1)
    with pytest.raises(TypeError, match=r"command 'invalid'.*must return a CommandTerm.*KernelCarrier"):
        CommandManager({"invalid": InvalidCfg()}, ctx, 2)


def test_numerical_model_input_accepts_concrete_kernel_carrier() -> None:
    declaration = TensorInput()
    carrier = KernelCarrier(torch.ones(2))

    def dispatch(ctx: ManagerContext, data: KernelCarrier) -> torch.Tensor:
        return data.values

    call = RLManagerTermResolver(sim_model_params={declaration: carrier}).resolve_reward(
        "test", RewardTerm(dispatch, declaration)
    )
    assert call.args[0].value is carrier


@pytest.mark.parametrize("value", [object(), {"values": torch.ones(2)}])
def test_numerical_model_input_rejects_non_kernel_values(value: Any) -> None:
    declaration = TensorInput()

    def dispatch(ctx: ManagerContext, data: torch.Tensor) -> torch.Tensor:
        return data

    with pytest.raises(TypeError, match="Tensor or kernel-data"):
        RLManagerTermResolver(sim_model_params={declaration: value}).resolve_reward(
            "test", RewardTerm(dispatch, declaration)
        )


def test_numerical_model_carrier_does_not_accept_any_annotation() -> None:
    declaration = TensorInput()

    def dispatch(ctx: ManagerContext, data: Any) -> torch.Tensor:
        return data.values

    with pytest.raises(TypeError, match="concrete annotation KernelCarrier"):
        RLManagerTermResolver(sim_model_params={declaration: KernelCarrier(torch.ones(2))}).resolve_reward(
            "test", RewardTerm(dispatch, declaration)
        )
