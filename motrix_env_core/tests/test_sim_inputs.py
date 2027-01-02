# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Joint selections compile exact targets and borrow live tensors.

The CPU Inductor regression is marked slow because it compiles numerical graphs;
all remaining contracts are model-only unit tests with no simulator dependency.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from unittest.mock import Mock

import pytest
import torch
from model_fakes import identity_entity_names

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.resolver import ConstantArg, SimArg
from motrix_env_core.manager.terms import canonicalize_term_args, canonicalize_term_kwargs
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.resolver import RLManagerTermResolver
from motrix_env_core.rl.manager.rewards import RewardTerm
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.input import JointValuesBinding
from motrix_env_core.sim.model import (
    ActuatorKpQuery,
    InitialJointPositionQuery,
    JointPositionLimitsQuery,
    LinkMassQuery,
    SimModel,
    SimModelDeclaration,
)
from motrix_env_core.sim.read import JointPositionQuery, JointVelocityQuery, SimDataQuery, SimDataQueryCompiler
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector


@pytest.fixture
def model() -> SimModel:
    names = ("left_knee", "right_hip", "left_hip")

    selections = (
        JointSelector(),
        JointSelector(names=names),
        JointSelector(patterns=("left_.*",)),
        JointSelector(names=("left_hip", "left_knee")),
        JointSelector(names=("left_hip", "right_hip", "left_knee")),
    )
    positions = ([0.25, -0.5, 1.5], [0.25, -0.5, 1.5], [0.25, 1.5], [1.5, 0.25], [1.5, -0.5, 0.25])
    return SimModel(
        entity_map=SceneEntityMap(
            entities={"robot": identity_entity_names(joints=names, links=("root",))}, root_links={"robot": "root"}
        ),
        query_values={
            InitialJointPositionQuery(selection): torch.tensor(value)
            for selection, value in zip(selections, positions, strict=True)
        },
    )


def test_joint_selector_model_properties_preserve_selection_and_order(model: SimModel) -> None:
    joints = JointSelector(names=("left_hip", "left_knee"))
    defaults = joints.default_position
    limits = joints.default_position_limits
    assert defaults == InitialJointPositionQuery(selection=joints)
    assert limits == JointPositionLimitsQuery(selection=joints)
    assert defaults.selection is joints
    assert limits.selection is joints
    torch.testing.assert_close(defaults.resolve(model, context="defaults"), torch.tensor([1.5, 0.25]))
    model = replace(
        model, query_values={**model.query_values, limits: (torch.tensor([-3.0, -1.0]), torch.tensor([3.0, 1.0]))}
    )
    lower, upper = limits.resolve(model, context="limits")
    torch.testing.assert_close(lower, torch.tensor([-3.0, -1.0]))
    torch.testing.assert_close(upper, torch.tensor([3.0, 1.0]))


def test_model_queries_borrow_precompiled_metadata(model: SimModel) -> None:
    gains = torch.tensor([2.0, 3.0])
    query = ActuatorKpQuery(ActuatorSelector(names=("left", "right")))
    metadata = replace(
        model, query_values={query: gains, LinkMassQuery(selection=LinkSelector(entity=None, names="root")): 2.5}
    )
    assert ActuatorKpQuery(ActuatorSelector(names=("left", "right"))).resolve(metadata, context="action") is gains
    assert LinkMassQuery(selection=LinkSelector(entity=None, names="root")).resolve(metadata, context="mass") == 2.5


def test_construction_input_errors_identify_the_consumer(model: SimModel) -> None:
    with pytest.raises(KeyError, match="event.nominal.*model query.*missing.*not declared"):
        ActuatorKpQuery(ActuatorSelector(names=("missing",))).resolve(model, context="event.nominal")


def test_environment_action_event_and_reward_share_one_model_input_resolution() -> None:
    from test_manager_sim_backend import _CtrlActionCfg, _FakeManagerCfg

    from motrix_env_core.manager.actions import ActionTerm
    from motrix_env_core.manager.context import BuildContext
    from motrix_env_core.manager.events import FuncEventCfg
    from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
    from motrix_env_core.rl.manager.rewards import FuncRewardCfg
    from motrix_env_core.sim.selection.joint import JointSelector
    from motrix_env_core.sim.write import JointVelocityWrite, SimWrite

    calls: list[str] = []
    position = torch.tensor([0.5, -0.5])

    @dataclass(frozen=True)
    class PositionInput(SimModelDeclaration[torch.Tensor]):
        def resolve(self, model: SimModel, *, context: str) -> torch.Tensor:
            calls.append(context)
            return position

    def write_position(
        ctx: ManagerContext,
        env_ids: torch.Tensor,
        position: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        output.copy_(position[:1].expand(env_ids.numel(), 1))

    action_inputs: list[torch.Tensor] = []

    class SharedInputActionCfg(_CtrlActionCfg):
        @property
        def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
            return {**super().simbinding, "position": PositionInput()}

        def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
            action_inputs.append(model["position"])
            return super().__call__(ctx, model=model)

    cfg = _FakeManagerCfg()
    cfg.actions = {"joint_position": SharedInputActionCfg()}
    cfg.events = {
        "position": FuncEventCfg(
            func=write_position,
            mode="sim_reset",
            params={
                "position": PositionInput(),
                "output": JointVelocityWrite(selection=JointSelector(entity=None, names=("left",))),
            },
        )
    }
    cfg.rewards = {"position": FuncRewardCfg(func=_identity, weight=1.0, params={"values": PositionInput()})}
    env = ManagerBasedRLEnv(cfg, backend="fake-manager")
    assert len(calls) == 1
    (expected,) = action_inputs
    assert env._runtime._resolved_sim_model_params[PositionInput()] is expected
    (reset_event,) = env._runtime._reset_program.sim_reset_terms
    event_call = reset_event.call
    assert event_call.kwargs["position"].value is expected
    term = env._runtime._reward_manager.terms["position"]
    call = RLManagerTermResolver(sim_model_params=env._runtime._resolved_sim_model_params).resolve_reward(
        "position", term
    )
    assert call.invoke(_context(env.num_envs)) is expected


def test_environment_rejects_structured_model_input_as_numerical_term_argument() -> None:
    from test_manager_sim_backend import _FakeManagerCfg

    from motrix_env_core.manager.context import BuildContext
    from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
    from motrix_env_core.rl.manager.rewards import RewardTermCfg

    @dataclass(frozen=True)
    class StructuredInput(SimModelDeclaration[tuple[str, ...]]):
        def resolve(self, model: SimModel, *, context: str) -> tuple[str, ...]:
            return ("joint",)

    class InvalidCfg(RewardTermCfg):
        def __call__(self, ctx: BuildContext) -> RewardTerm:
            return RewardTerm(_identity, StructuredInput())

    cfg = _FakeManagerCfg()
    cfg.rewards = {"invalid": InvalidCfg(weight=1.0)}
    with pytest.raises(TypeError, match=r"reward.invalid.args\[0\].*Tensor|kernel.data"):
        ManagerBasedRLEnv(cfg, backend="fake-manager")


def test_selector_is_reusable_across_signals_and_each_requests_only_one_query(model: SimModel) -> None:
    selection = JointSelector(patterns=("left_.*",))
    position = JointPositionQuery(selection=selection)
    velocity = JointVelocityQuery(selection=selection)

    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = model.entity_map
    position.compile_with(compiler)
    velocity.compile_with(compiler)
    compiler.compile_joints_position.assert_called_once_with(("left_knee", "left_hip"))
    compiler.compile_joints_velocity.assert_called_once_with(("left_knee", "left_hip"))
    assert position.selection is velocity.selection is selection


def test_declaration_equality_preserves_selection_and_target_order(model: SimModel) -> None:
    pattern = JointPositionQuery(selection=JointSelector(patterns=("left_.*",)))
    exact = JointPositionQuery(selection=JointSelector(names=("left_knee", "left_hip")))
    reversed_order = JointPositionQuery(selection=JointSelector(names=("left_hip", "left_knee")))
    assert len({pattern, exact, reversed_order}) == 3
    assert pattern.selection.resolve(model.entity_map) == exact.selection.resolve(model.entity_map)
    assert reversed_order.selection.resolve(model.entity_map) == ("left_hip", "left_knee")


def test_default_selection_uses_entity_model_order(model: SimModel) -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = model.entity_map
    JointPositionQuery(selection=JointSelector()).compile_with(compiler)
    compiler.compile_joints_position.assert_called_once_with(tuple(model.entity_map.entities["robot"].joints.values()))


def test_query_compilation_preserves_declaration_error_context(model: SimModel) -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = model.entity_map
    declaration = JointPositionQuery(selection=JointSelector(entity="missing"))
    with pytest.raises(ValueError, match="Simulator query.*unknown entity"):
        declaration.compile_with(compiler)


@pytest.mark.parametrize(
    "declaration", [JointPositionQuery(selection=JointSelector()), JointVelocityQuery(selection=JointSelector())]
)
def test_canonicalize_accepts_query_declarations_without_copying(declaration: SimDataQuery) -> None:
    assert canonicalize_term_args((declaration,), context="reward.energy")[0] is declaration
    assert canonicalize_term_kwargs({"values": declaration}, context="reward.energy")["values"] is declaration


def _context(count: int) -> ManagerContext:
    return RLManagerContext(
        rand=RandomSource(),
        env_id=torch.arange(count),
        actions={},
        commands={},
        metrics={},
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


def _identity(ctx: ManagerContext, values: torch.Tensor) -> torch.Tensor:
    return values


def _energy(ctx: ManagerContext, values: torch.Tensor) -> torch.Tensor:
    return values.square().sum(dim=-1)


@pytest.mark.parametrize(
    "declaration", [JointPositionQuery(selection=JointSelector()), JointVelocityQuery(selection=JointSelector())]
)
@pytest.mark.parametrize("keyword", [False, True], ids=["args", "kwargs"])
def test_resolver_uses_query_tensor_and_matches_original_tensor_term(
    model: SimModel, declaration: SimDataQuery, keyword: bool
) -> None:
    values = torch.tensor([[1.0, 2.0], [-3.0, 4.0]])
    resolver = RLManagerTermResolver({declaration: "values"})
    term = RewardTerm(_energy, kwargs={"values": declaration}) if keyword else RewardTerm(_energy, declaration)
    call = resolver.resolve_reward("energy", term)
    argument = call.kwargs["values"] if keyword else call.args[0]
    assert isinstance(argument, SimArg)
    assert argument.key == "values"
    baseline = RLManagerTermResolver().resolve_reward("energy", RewardTerm(_energy, values))
    context = _context(values.shape[0])
    sim_states = {"values": values}
    identity = resolver.resolve_reward("identity", RewardTerm(_identity, declaration))
    assert identity.invoke(context, sim_states=sim_states) is values

    torch.testing.assert_close(call.invoke(context, sim_states=sim_states), torch.tensor([5.0, 25.0]))
    torch.testing.assert_close(call.invoke(context, sim_states=sim_states), baseline.invoke(context))
    torch.testing.assert_close(values, torch.tensor([[1.0, 2.0], [-3.0, 4.0]]))
    values.add_(1.0)
    torch.testing.assert_close(call.invoke(context, sim_states=sim_states), baseline.invoke(context))
    assert identity.invoke(context, sim_states=sim_states) is values
    replacement = torch.full_like(values, 3.0)
    second_context = _context(replacement.shape[0])
    replacement_inputs = {"values": replacement}
    assert identity.invoke(second_context, sim_states=replacement_inputs) is replacement
    torch.testing.assert_close(call.invoke(second_context, sim_states=replacement_inputs), torch.tensor([18.0, 18.0]))


def test_resolver_rejects_query_without_compiled_binding() -> None:
    with pytest.raises(ValueError):
        RLManagerTermResolver().resolve_reward(
            "energy", RewardTerm(_energy, JointPositionQuery(selection=JointSelector()))
        )


@pytest.mark.parametrize(
    "declaration", [JointPositionQuery(selection=JointSelector()), JointVelocityQuery(selection=JointSelector())]
)
@pytest.mark.parametrize("keyword", [False, True])
def test_resolver_rejects_mismatched_query_annotation(
    model: SimModel, declaration: SimDataQuery, keyword: bool
) -> None:
    resolver = RLManagerTermResolver({declaration: "values"})

    def wrong_type(ctx: RLManagerContext, values: float) -> torch.Tensor:
        return ctx.reward + values

    term = RewardTerm(wrong_type, kwargs={"values": declaration}) if keyword else RewardTerm(wrong_type, declaration)
    with pytest.raises(TypeError, match="reward.bad.values.*Tensor"):
        resolver.resolve_reward("bad", term)


@pytest.mark.parametrize(
    "selection",
    [JointSelector(), JointSelector(names=("left_knee", "right_hip", "left_hip"))],
    ids=["all", "explicit-full"],
)
def test_default_joint_position_full_selection_borrows_model_tensor(model: SimModel, selection: JointSelector) -> None:
    declaration = InitialJointPositionQuery(selection=selection)
    resolved = declaration.resolve(model, context="default_position")
    assert resolved is model.query_values[declaration]
    assert resolved.shape == (3,)
    torch.testing.assert_close(resolved, torch.tensor([0.25, -0.5, 1.5]))


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        (JointSelector(patterns=("left_.*",)), [0.25, 1.5]),
        (JointSelector(names=("left_hip", "left_knee")), [1.5, 0.25]),
        (JointSelector(names=("left_hip", "right_hip", "left_knee")), [1.5, -0.5, 0.25]),
    ],
    ids=["pattern-subset", "reordered-subset", "reordered-full"],
)
def test_default_joint_position_selection_preserves_order_without_batch_expansion(
    model: SimModel, selection: JointSelector, expected: list[float]
) -> None:
    resolved = InitialJointPositionQuery(selection=selection).resolve(model, context="default_position")
    assert resolved.shape == (len(expected),)
    torch.testing.assert_close(resolved, torch.tensor(expected))
    torch.testing.assert_close(model.query_values[InitialJointPositionQuery()], torch.tensor([0.25, -0.5, 1.5]))


@pytest.mark.parametrize("keyword", [False, True], ids=["args", "kwargs"])
def test_resolver_model_input_is_shared_constant_not_state_query(model: SimModel, keyword: bool) -> None:
    declaration = InitialJointPositionQuery(selection=JointSelector(names=("left_hip", "left_knee")))
    values = declaration.resolve(model, context="default_position")
    assert canonicalize_term_args((declaration,), context="default_position")[0] is declaration
    assert canonicalize_term_kwargs({"values": declaration}, context="default_position")["values"] is declaration
    resolver = RLManagerTermResolver(sim_model_params={declaration: values})
    term = RewardTerm(_identity, kwargs={"values": declaration}) if keyword else RewardTerm(_identity, declaration)
    call = resolver.resolve_reward("default_position", term)
    argument = call.kwargs["values"] if keyword else call.args[0]
    assert isinstance(argument, ConstantArg)
    assert argument.value is values
    for count in (2, 4):
        result = call.invoke(_context(count))
        assert result is values
        assert result.shape == (2,)
        torch.testing.assert_close(result, torch.tensor([1.5, 0.25]))


@pytest.mark.slow
def test_fullgraph_inductor_bound_input_matches_query_after_inplace_refresh(model: SimModel) -> None:
    """CPU codegen must trace the bound tensor without breaks or refresh recompiles."""
    values = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    declaration = JointPositionQuery(selection=JointSelector())
    input_call = RLManagerTermResolver({declaration: "values"}).resolve_reward(
        "input_energy", RewardTerm(_energy, kwargs={"values": declaration})
    )
    query = JointPositionQuery(
        selection=JointSelector(entity=None, names=tuple(model.entity_map.entities["robot"].joints.values()))
    )
    query_call = RLManagerTermResolver({query: "values"}).resolve_reward("query_energy", RewardTerm(_energy, query))
    context = _context(values.shape[0])
    sim_states = {"values": values}
    graphs: list[torch.fx.GraphModule] = []

    def counting_inductor(graph: torch.fx.GraphModule, inputs: list[torch.Tensor]) -> Callable:
        graphs.append(graph)
        return torch._inductor.compile(graph, inputs)

    compiled_input = torch.compile(input_call.invoke, backend=counting_inductor, fullgraph=True)
    compiled_query = torch.compile(query_call.invoke, backend=counting_inductor, fullgraph=True)
    for refresh in range(3):
        values.add_(float(refresh))
        expected = _energy(context, values)
        torch.testing.assert_close(compiled_input(context, sim_states=sim_states), expected)
        torch.testing.assert_close(compiled_query(context, sim_states=sim_states), expected)
        if refresh == 0:
            initial_graph_count = len(graphs)
            assert initial_graph_count > 0
        assert len(graphs) == initial_graph_count


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        (JointSelector(), [2.0, 3.0, -1.0]),
        (JointSelector(names=("left_hip", "left_knee")), [-1.0, 2.0]),
        (JointSelector(patterns=("left_.*",)), [2.0, -1.0]),
    ],
    ids=["model-order", "explicit-order", "pattern-subset"],
)
def test_joint_values_follow_selection_not_mapping_order(
    model: SimModel, selection: JointSelector, expected: list[float]
) -> None:
    declaration = JointValuesBinding(
        selection=selection, values={"left_hip": -1.0, "unused": 99.0, "right_hip": 3.0, "left_knee": 2.0}
    )
    values = declaration.resolve(model, context="reward.pose.weights")
    assert values.shape == (len(expected),)
    assert values.dtype is torch.float32
    assert values.device.type == "cpu"
    torch.testing.assert_close(values, torch.tensor(expected))


def test_joint_values_follow_binding_device(model: SimModel) -> None:
    declaration = JointValuesBinding(selection=JointSelector(names=("left_knee",)), values={"left_knee": 2.5})
    with torch.device("meta"):
        values = declaration.resolve(model, context="weights")
    assert values.device.type == "meta"


def test_joint_values_snapshot_mapping_and_hash_independent_of_insertion_order(model: SimModel) -> None:
    source = {"left_hip": 1.0, "left_knee": 2.0}
    selection = JointSelector(names=("left_knee", "left_hip"))
    declaration = JointValuesBinding(selection=selection, values=source)
    equivalent = JointValuesBinding(selection=selection, values=dict(reversed(tuple(source.items()))))
    source["left_hip"] = 100.0
    source.clear()
    assert declaration == equivalent
    assert hash(declaration) == hash(equivalent)
    assert len({declaration, equivalent}) == 1
    torch.testing.assert_close(declaration.resolve(model, context="weights"), torch.tensor([2.0, 1.0]))


def test_joint_values_missing_selected_names_report_parameter_context(model: SimModel) -> None:
    declaration = JointValuesBinding(values={"left_hip": 1.0})
    with pytest.raises(KeyError, match="reward.pose.weights.*left_knee.*right_hip"):
        declaration.resolve(model, context="reward.pose.weights")


def test_joint_values_bind_as_shared_constant_tensor(model: SimModel) -> None:
    declaration = JointValuesBinding(selection=JointSelector(names=("left_knee",)), values={"left_knee": 2.5})
    values = declaration.resolve(model, context="weights")
    resolver = RLManagerTermResolver(sim_model_params={declaration: values})
    call = resolver.resolve_reward("constant", RewardTerm(_identity, declaration))
    assert isinstance(call.args[0], ConstantArg)
    for count in (2, 4):
        assert call.invoke(_context(count)) is values


def test_joint_position_limits_borrow_full_order_and_select_named_order(model: SimModel) -> None:
    lower = torch.tensor([-1.0, -2.0, -3.0])
    upper = torch.tensor([1.0, 2.0, 3.0])
    limits = torch.stack((lower, upper), dim=-1)
    selected = JointPositionLimitsQuery(JointSelector(names=("left_hip", "left_knee")))
    model = replace(model, query_values={JointPositionLimitsQuery(): limits, selected: limits[[2, 0]]})
    assert JointPositionLimitsQuery().resolve(model, context="action") is limits
    selected_bounds = selected.resolve(model, context="action")
    torch.testing.assert_close(selected_bounds, torch.tensor([[-3.0, 3.0], [-1.0, 1.0]]))


def test_joint_position_limits_missing_declaration_identifies_consumer(model: SimModel) -> None:
    with pytest.raises(KeyError, match="action.*not declared before compilation"):
        JointPositionLimitsQuery().resolve(model, context="action")
