# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from unittest.mock import Mock

import gymnasium as gym
import pytest
import torch
from test_functional_terms import _context

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.manager.actions import ActionCfg, ActionTerm, ManagerActionsCfg
from motrix_env_core.manager.commands import CommandCfg, CommandTerm, ManagerCommandsCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventCfg, EventManager, EventTerm, FuncEventCfg, ManagerEventsCfg
from motrix_env_core.manager.observations import (
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ObservationTermCfg,
    ObsTerm,
    assemble_observation_terms,
    create_observation_groups,
)
from motrix_env_core.manager.reset import ResetManager
from motrix_env_core.manager.resolver import ResolvedResetProgram, resolve_observation_calls
from motrix_env_core.manager.runtime import _collect_model_queries
from motrix_env_core.mdp.randomization import randomize_parameter
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.metrics import MetricsManager
from motrix_env_core.rl.manager.rewards import ManagerRewardsCfg, RewardManager, RewardTerm, RewardTermCfg
from motrix_env_core.rl.manager.terminations import ManagerTerminationsCfg, TerminationTerm, TerminationTermCfg
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.model import JointDampingQuery
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import WriteProgram


def test_event_model_inputs_are_automatically_collected_and_ordered() -> None:
    forward_selection = JointSelector(names=("left", "right"))
    reverse_selection = JointSelector(names=("right", "left"))
    forward = FuncEventCfg(
        mode="sim_reset",
        func=randomize_parameter,
        params={
            "output": forward_selection.write.damping,
            "nominal": forward_selection.default_damping,
            "ranges": (1.0, 1.0),
        },
    )
    reverse = FuncEventCfg(
        mode="sim_reset",
        func=randomize_parameter,
        params={
            "output": reverse_selection.write.damping,
            "nominal": reverse_selection.default_damping,
            "ranges": (1.0, 1.0),
        },
    )
    absolute = FuncEventCfg(
        mode="sim_reset",
        func=randomize_parameter,
        params={
            "output": forward_selection.write.damping,
            "ranges": (0.1, 0.2),
            "operation": "abs",
            "nominal": torch.empty(0),
        },
    )
    cfg = ManagerBasedRLEnvCfg(events={"forward": forward, "same": forward, "reverse": reverse, "absolute": absolute})
    declarations = _collect_model_queries(cfg, {})
    assert len(declarations) == 2
    assert set(declarations) == {
        JointDampingQuery(selection=forward_selection),
        JointDampingQuery(selection=reverse_selection),
    }
    absolute_only = ManagerBasedRLEnvCfg(events={"absolute": absolute})
    assert _collect_model_queries(absolute_only, {}) == ()


@configclass
class _CommandCfg(CommandCfg):
    def __call__(self, ctx: BuildContext) -> CommandTerm:
        raise AssertionError("Normalization must not execute command factories")


@configclass
class _ActionCfg(ActionCfg):
    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        raise AssertionError("Normalization must not build action spaces")

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        raise AssertionError("Normalization must not execute action factories")


def _reward(ctx: RLManagerContext) -> torch.Tensor:
    return torch.ones_like(ctx.reward)


@configclass
class _RewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(_reward)


@configclass
class _TerminationCfg(TerminationTermCfg):
    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        raise AssertionError("Normalization must not execute termination factories")


def _observe(ctx: ManagerContext) -> torch.Tensor:
    return torch.ones((ctx.env_id.shape[0], 2))


@configclass
class _ObservationCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(_observe)


@configclass
class _EventCfg(EventCfg):
    def __call__(self, ctx: BuildContext) -> EventTerm:
        raise AssertionError("Normalization must not execute event factories")


@configclass
class _Commands(ManagerCommandsCfg):
    first: CommandCfg = _CommandCfg()
    disabled: CommandCfg | None = None
    last: CommandCfg = _CommandCfg()


@configclass
class _Actions(ManagerActionsCfg):
    first: ActionCfg = _ActionCfg()
    disabled: ActionCfg | None = None
    last: ActionCfg = _ActionCfg()


@configclass
class _Rewards(ManagerRewardsCfg):
    first: RewardTermCfg = _RewardCfg(weight=0.0)
    disabled: RewardTermCfg | None = None
    last: RewardTermCfg | None = _RewardCfg(weight=1.0)


@configclass
class _Terminations(ManagerTerminationsCfg):
    first: TerminationTermCfg = _TerminationCfg()
    disabled: TerminationTermCfg | None = None
    last: TerminationTermCfg = _TerminationCfg()


@configclass
class _Policy(ManagerObservationGroupCfg):
    terms: dict[str, ObservationTermCfg | None] = {
        "first": _ObservationCfg(history_length=2, flatten_history_dim=False),
        "disabled": None,
        "last": _ObservationCfg(history_length=2, flatten_history_dim=False),
    }


@configclass
class _Events(ManagerEventsCfg):
    first: EventCfg = _EventCfg(mode="sim_reset")
    disabled: EventCfg | None = None
    last: EventCfg | None = _EventCfg(mode="sim_reset")


_GROUP_CASES = [
    pytest.param(_Commands, "commands", lambda cfg: cfg.command_cfgs(), CommandCfg, id="commands"),
    pytest.param(_Actions, "actions", lambda cfg: cfg.action_cfgs(), ActionCfg, id="actions"),
    pytest.param(_Rewards, "rewards", lambda cfg: cfg.reward_cfgs(), RewardTermCfg, id="rewards"),
    pytest.param(
        _Terminations, "terminations", lambda cfg: cfg.termination_cfgs(), TerminationTermCfg, id="terminations"
    ),
    pytest.param(_Events, "events", lambda cfg: cfg.event_cfgs(), EventCfg, id="reset-events"),
    pytest.param(
        _Policy, "observations", lambda cfg: cfg.observation_cfgs()["policy"], ObservationTermCfg, id="observations"
    ),
]


def _env_with_group(field: str, group: object) -> ManagerBasedRLEnvCfg:
    value = {"policy": group} if field == "observations" else group
    return ManagerBasedRLEnvCfg(scene=SceneCfg(), **{field: value})


@pytest.mark.parametrize("group_type,field,accessor,item_type", _GROUP_CASES)
@pytest.mark.parametrize("as_dict", [False, True], ids=["native", "dict"])
@pytest.mark.parametrize("group_first", [False, True], ids=["env-first", "group-first"])
def test_group_and_env_normalization_preserve_enabled_order(
    group_type: type,
    field: str,
    accessor: Callable,
    item_type: type,
    as_dict: bool,
    group_first: bool,
) -> None:
    group = group_type()
    declarations = (
        group.terms
        if field == "observations"
        else {"first": group.first, "disabled": group.disabled, "last": group.last}
    )
    source = {"first": declarations["first"], "disabled": None, "last": declarations["last"]} if as_dict else group
    cfg = _env_with_group(field, source)
    if group_first:
        assert list(group.to_dict()) == ["first", "last"]
    normalized = accessor(cfg)
    assert list(normalized) == ["first", "last"]
    assert all(isinstance(term, item_type) for term in normalized.values())
    assert list(group.to_dict()) == ["first", "last"]
    assert accessor(cfg) == normalized
    # Each result is a mapping snapshot, not a mutable view of the declaration.
    normalized.clear()
    assert list(accessor(cfg)) == ["first", "last"]
    assert declarations["disabled"] is None
    if as_dict:
        assert source["disabled"] is None


@pytest.mark.parametrize("group_type,field,accessor,item_type", _GROUP_CASES)
@pytest.mark.parametrize("bad", [False, 0, "typo", object()], ids=["bool", "number", "string", "object"])
def test_invalid_non_none_values_are_diagnosed_by_both_public_entries(
    group_type: type, field: str, accessor: Callable, item_type: type, bad: object
) -> None:
    group = group_type()
    if field == "observations":
        group.terms["disabled"] = bad
    else:
        group.disabled = bad
    with pytest.raises(TypeError) as group_error:
        group.to_dict()
    cfg = _env_with_group(field, group)
    with pytest.raises(TypeError) as native_error:
        accessor(cfg)
    cfg = _env_with_group(field, {"disabled": bad})
    with pytest.raises(TypeError) as dict_error:
        accessor(cfg)
    for error in (group_error, native_error, dict_error):
        message = str(error.value)
        assert "disabled" in message
        assert item_type.__name__ in message
        assert type(bad).__name__ in message


@pytest.mark.parametrize("group_type,field,accessor,item_type", _GROUP_CASES)
def test_plain_dataclass_is_not_a_native_manager_group(
    group_type: type, field: str, accessor: Callable, item_type: type
) -> None:
    @dataclass
    class PlainGroup:
        disabled: None = None

    with pytest.raises(TypeError, match=group_type.__bases__[0].__name__):
        accessor(_env_with_group(field, PlainGroup()))


@configclass
class _Observations(ManagerObservationsCfg):
    policy: ManagerObservationGroupCfg = _Policy()


@pytest.mark.parametrize("as_dict", [False, True], ids=["native", "dict"])
@pytest.mark.parametrize("disable_policy", [False, True], ids=["policy-enabled", "policy-disabled"])
def test_outer_observation_none_preserves_order_and_required_policy(as_dict: bool, disable_policy: bool) -> None:
    @configclass
    class Observations(ManagerObservationsCfg):
        policy: ManagerObservationGroupCfg | None = _Policy()
        disabled: ManagerObservationGroupCfg | None = None
        critic: ManagerObservationGroupCfg = _Policy()

    observations = Observations(policy=None if disable_policy else _Policy())
    source = (
        {"policy": observations.policy, "disabled": None, "critic": observations.critic} if as_dict else observations
    )
    cfg = ManagerBasedRLEnvCfg(scene=SceneCfg(), observations=source)
    expected = ["critic"] if disable_policy else ["policy", "critic"]
    assert list(observations.to_dict()) == expected
    assert list(cfg.observation_group_cfgs()) == expected
    assert list(cfg.observation_cfgs()) == expected
    ctx = BuildContext(cfg, actions={}, commands={}, num_envs=2, seed=1)
    calls = resolve_observation_calls(assemble_observation_terms(cfg, ctx))
    if disable_policy:
        with pytest.raises(ValueError, match="requires a 'policy' observation group"):
            create_observation_groups(cfg, _context(), calls)
    else:
        assert list(create_observation_groups(cfg, _context(), calls)) == expected


def test_native_observation_container_retains_group_metadata_and_term_history() -> None:
    for history_length in (None, 3):
        policy = _Policy(history_length=history_length, flatten_history_dim=False)
        observations = _Observations(policy=policy)
        cfg = ManagerBasedRLEnvCfg(scene=SceneCfg(), observations=observations)
        assert list(observations.to_dict()) == ["policy"]
        assert list(policy.to_dict()) == ["first", "last"]
        assert list(cfg.observation_cfgs()["policy"]) == ["first", "last"]
        group_cfg = cfg.observation_group_cfgs()["policy"]
        assert group_cfg.history_length == history_length
        assert group_cfg.flatten_history_dim is False
        ctx = BuildContext(cfg, actions={}, commands={}, num_envs=2, seed=1)
        group = create_observation_groups(
            cfg, _context(), resolve_observation_calls(assemble_observation_terms(cfg, ctx))
        )["policy"]
        assert [term.name for term in group.terms] == ["first", "last"]
        assert group.output_shape == (2 if history_length is None else 3, 4)
        assert all(term.history_length == (2 if history_length is None else 3) for term in group.terms)
        assert all(term.flatten_history_dim is False for term in group.terms)


@configclass
class _DependencyRewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        ctx.commands["required_command"]
        raise AssertionError("Disabled factory must never execute")


@configclass
class _ParentRewards(ManagerRewardsCfg):
    needs_command: RewardTermCfg | None = _DependencyRewardCfg(weight=1.0)
    zero: RewardTermCfg = _RewardCfg(weight=0.0)


@configclass
class _ChildRewards(_ParentRewards):
    needs_command: RewardTermCfg | None = None


@configclass
class _ChildEnvCfg(ManagerBasedRLEnvCfg):
    rewards: _ChildRewards = _ChildRewards()


def test_inherited_none_is_instance_local_and_zero_weight_still_builds() -> None:
    first, second = _ChildEnvCfg(scene=SceneCfg()), _ChildEnvCfg(scene=SceneCfg())
    parent = _ParentRewards()
    assert list(parent.to_dict()) == ["needs_command", "zero"]
    assert list(first.reward_cfgs()) == ["zero"]
    assert list(first.rewards.to_dict()) == ["zero"]
    ctx = BuildContext(first, actions={}, commands={}, num_envs=2, seed=1)
    manager = RewardManager(first.reward_cfgs(), ctx, num_envs=2)
    assert list(manager.terms) == ["zero"]
    first.rewards.zero.weight = 2.0
    first.rewards.needs_command = _RewardCfg(weight=1.0)
    assert list(first.reward_cfgs()) == ["needs_command", "zero"]
    assert list(second.reward_cfgs()) == ["zero"]
    assert second.rewards.zero.weight == 0.0
    assert parent.needs_command is not None
    assert _ChildRewards().needs_command is None


def test_event_dict_filters_none_without_executing_factories() -> None:
    cfg = ManagerBasedRLEnvCfg(
        scene=SceneCfg(), events={"first": _EventCfg(mode="step"), "disabled": None, "last": _EventCfg(mode="step")}
    )
    assert list(cfg.event_cfgs()) == ["first", "last"]
    assert isinstance(cfg.events, dict)
    assert cfg.events["disabled"] is None
    cfg.events["invalid"] = False
    with pytest.raises(TypeError) as error:
        cfg.event_cfgs()
    assert "invalid" in str(error.value)
    assert "EventCfg" in str(error.value)
    assert "bool" in str(error.value)


@pytest.mark.parametrize("as_dict", [False, True], ids=["native", "dict"])
def test_reset_events_accept_disabled_only_group_without_write_dependencies(as_dict: bool) -> None:
    @configclass
    class DisabledEvents(ManagerEventsCfg):
        missing_dependency: EventCfg | None = None

    source = {"missing_dependency": None} if as_dict else DisabledEvents()
    cfg = ManagerBasedRLEnvCfg(scene=SceneCfg(), events=source)
    assert cfg.event_cfgs() == {}
    ctx = BuildContext(cfg, actions={}, commands={}, num_envs=2, seed=1)
    sim = Mock(spec=SimBackend)
    sim.compile_writes.return_value = Mock(spec=WriteProgram)
    manager = EventManager(cfg.event_cfgs(), ctx)
    program = ResolvedResetProgram(
        context=_context(),
        sim_states={},
        command_updates=(),
        episode_reset_calls=(),
        command_reset_hooks=(),
        sim_reset_terms=(),
    )
    reset = ResetManager(
        manager.sim_reset_terms(),
        sim,
        program,
        compile=False,
        reset_metrics=MetricsManager(program.context.env_id.numel()).reset,
    )
    assert reset.terms == {}
    assert reset.writes == {}
    assert reset.buffers == ()
    sim.compile_writes.assert_called_once_with({}, reset=True, reset_overrides=False)
    ids = torch.tensor([1])
    episode_reset = torch.ones(1, dtype=torch.bool)
    reset.reset_sim(ids, episode_reset)
    reset.program.execute.assert_called_once_with(ids)


@pytest.mark.parametrize("bad", [False, 0, "typo"])
def test_explicit_observation_terms_validate_both_entries(bad: object) -> None:
    group = ManagerObservationGroupCfg(terms={"invalid": bad})
    cfg = _env_with_group("observations", group)
    for normalize in (group.to_dict, cfg.observation_cfgs):
        with pytest.raises(TypeError, match="invalid.*ObservationTermCfg"):
            normalize()


def test_explicit_observation_terms_retain_metadata_and_filter_disabled_entries() -> None:
    cfg = ManagerBasedRLEnvCfg(
        scene=SceneCfg(),
        observations={
            "policy": ManagerObservationGroupCfg(
                terms={"first": _ObservationCfg(), "last": None},
                enable_corruption=True,
                history_length=3,
                flatten_history_dim=False,
            )
        },
    )
    group = cfg.observations["policy"]
    assert isinstance(group, ManagerObservationGroupCfg)
    assert isinstance(group.terms["first"], _ObservationCfg)
    assert group.terms["last"] is None
    assert group.enable_corruption is True
    assert group.history_length == 3
    assert group.flatten_history_dim is False
    normalized = cfg.observation_cfgs()["policy"]
    assert list(normalized) == ["first"]
    normalized.clear()
    assert list(cfg.observation_cfgs()["policy"]) == ["first"]


def test_explicit_observation_term_defaults_are_independent() -> None:
    first, second = ManagerObservationGroupCfg(), ManagerObservationGroupCfg()
    first.terms["state"] = _ObservationCfg()
    assert second.terms == {}
