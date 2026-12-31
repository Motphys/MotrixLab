# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Functional scalar configs bind named inputs once, without an environment."""

from dataclasses import dataclass
from functools import partial

import pytest
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.resolver import RLManagerTermResolver
from motrix_env_core.rl.manager.rewards import FuncRewardCfg, RewardManager, RewardTerm, RewardTermCfg
from motrix_env_core.rl.manager.terminations import (
    FuncTerminationCfg,
    TerminationManager,
    TerminationTerm,
    TerminationTermCfg,
)
from motrix_env_core.sim.read import JointPositionQuery
from motrix_env_core.sim.selection.joint import JointSelector


@pytest.fixture(autouse=True)
def isolated_compile_cache(request: pytest.FixtureRequest) -> None:
    # Each test resolves an independent fixed program over the shared invoke method.
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)


def _build_context() -> BuildContext:
    return BuildContext(cfg=ManagerBasedRLEnvCfg(), num_envs=2, seed=17, actions={}, commands={})


def _context() -> ManagerContext:
    return RLManagerContext(
        rand=RandomSource(),
        env_id=torch.arange(2),
        actions={},
        commands={},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(2, dtype=torch.bool),
        terminated=torch.zeros(2, dtype=torch.bool),
        truncated=torch.zeros(2, dtype=torch.bool),
        sim_failed=torch.zeros(2, dtype=torch.bool),
        episode_steps=torch.zeros(2, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        reward=torch.zeros(2),
    )


def _defaults(context: ManagerContext, scale: float = 2.0, *, offset: float = 1.0) -> torch.Tensor:
    return context.env_id * scale + offset


def _named_params(
    context: ManagerContext, /, scale: float = 2.0, bias: float = 1.0, *, gain: float = 3.0
) -> torch.Tensor:
    return (context.env_id * scale + bias) * gain


def _query(context: ManagerContext, *, values: torch.Tensor, threshold: float = 2.0) -> torch.Tensor:
    return values[:, 0] > threshold


@pytest.mark.parametrize("kind", ["reward", "termination"])
@pytest.mark.parametrize("compiled", [False, True])
def test_named_and_keyword_only_params_bind_before_execution(kind: str, compiled: bool) -> None:
    context = _build_context()
    if kind == "reward":
        cfg = FuncRewardCfg(func=_named_params, params={"scale": 4.0, "gain": 2.0}, weight=0.5)
        assert isinstance(cfg, RewardTermCfg)
        manager = RewardManager({"score": cfg}, context, context.num_envs)
        term = manager.terms["score"]
        assert isinstance(term, RewardTerm)
        call = RLManagerTermResolver().resolve_reward("score", term)
    else:
        cfg = FuncTerminationCfg(func=_named_params, params={"scale": 4.0, "gain": 2.0})
        assert isinstance(cfg, TerminationTermCfg)
        manager = TerminationManager({"score": cfg}, context)
        term = manager.terms["score"]
        assert isinstance(term, TerminationTerm)
        call = RLManagerTermResolver().resolve_termination("score", term)
    assert term.dispatch is _named_params
    assert term.args == ()
    assert term.kwargs == {"scale": 4.0, "bias": 1.0, "gain": 2.0}
    invoke = torch.compile(call.invoke, backend="eager", fullgraph=True) if compiled else call.invoke
    torch.testing.assert_close(invoke(_context()), torch.tensor([2.0, 10.0]))
    # Binding is not deferred until invoke, nor sensitive to subsequent cfg edits.
    cfg.params["scale"] = 100.0
    torch.testing.assert_close(invoke(_context()), torch.tensor([2.0, 10.0]))


def test_params_default_is_independent_and_function_defaults_are_materialized() -> None:
    first = FuncRewardCfg(func=_defaults, weight=1.0)
    second = FuncRewardCfg(func=_defaults, weight=1.0)
    first.params["scale"] = 4.0
    assert second.params == {}
    term = second(_build_context())
    assert term.args == ()
    assert term.kwargs == {"scale": 2.0, "offset": 1.0}
    call = RLManagerTermResolver().resolve_reward("defaults", term)
    torch.testing.assert_close(call.invoke(_context()), torch.tensor([1.0, 3.0]))


@dataclass(frozen=True, slots=True)
class _Buffer:
    value: torch.Tensor


_DEFAULT_TENSOR = torch.tensor([2.0, 3.0])
_DEFAULT_BUFFER = _Buffer(torch.tensor([4.0, 5.0]))


def _mutable_defaults(
    context: ManagerContext, values: torch.Tensor = _DEFAULT_TENSOR, *, state: _Buffer = _DEFAULT_BUFFER
) -> torch.Tensor:
    return values + state.value


def test_uncopyable_default_reports_term_and_parameter() -> None:
    nonleaf = torch.ones(2, requires_grad=True) * 2.0

    def score(context: ManagerContext, values: torch.Tensor = nonleaf) -> torch.Tensor:
        return values

    with pytest.raises(TypeError, match=r"reward.score.*params.values.*cannot be copied"):
        RewardManager({"score": FuncRewardCfg(func=score, weight=1.0)}, _build_context(), 2)


def test_default_tensors_and_kernel_data_are_copied_for_each_build() -> None:
    cfg = FuncRewardCfg(func=_mutable_defaults, weight=1.0)
    first = cfg(_build_context())
    second = cfg(_build_context())
    first.kwargs["values"].add_(10.0)
    first.kwargs["state"].value.add_(20.0)
    assert second.kwargs["values"].data_ptr() != first.kwargs["values"].data_ptr()
    assert second.kwargs["state"].value.data_ptr() != first.kwargs["state"].value.data_ptr()
    torch.testing.assert_close(second.kwargs["values"], torch.tensor([2.0, 3.0]))
    torch.testing.assert_close(second.kwargs["state"].value, torch.tensor([4.0, 5.0]))
    torch.testing.assert_close(_DEFAULT_TENSOR, torch.tensor([2.0, 3.0]))
    torch.testing.assert_close(_DEFAULT_BUFFER.value, torch.tensor([4.0, 5.0]))


def _static_values(
    context: ManagerContext,
    enabled: bool,
    count: int,
    scale: float,
    label: str,
    bounds: tuple[float, float],
    state: _Buffer,
) -> torch.Tensor:
    return state.value * (scale if enabled and label == "selected" else 0.0) + count + bounds[0]


def test_existing_static_argument_kinds_are_accepted_without_name_based_injection() -> None:
    cfg = FuncRewardCfg(
        func=_static_values,
        weight=1.0,
        params={
            "enabled": True,
            "count": 2,
            "scale": 0.5,
            "label": "selected",
            "bounds": (1.0, 3.0),
            "state": _Buffer(torch.tensor([2.0, 4.0])),
        },
    )
    term = cfg(_build_context())
    call = RLManagerTermResolver().resolve_reward("static", term)
    torch.testing.assert_close(call.invoke(_context()), torch.tensor([4.0, 5.0]))


@pytest.mark.parametrize("compiled", [False, True])
def test_keyword_query_rebinds_context_and_inputs_for_both_scalar_kinds(compiled: bool) -> None:
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    build = _build_context()
    reward = FuncRewardCfg(func=_query, params={"values": query}, weight=1.0)(build)
    termination = FuncTerminationCfg(func=_query, params={"values": query})(build)
    assert reward.kwargs["values"] == query
    assert termination.kwargs["values"] == query
    resolver = RLManagerTermResolver({query: "position"})
    calls = [resolver.resolve_reward("score", reward), resolver.resolve_termination("limit", termination)]
    for call in calls:
        invoke = torch.compile(call.invoke, backend="eager", fullgraph=True) if compiled else call.invoke
        context = _context()
        inputs = {"position": torch.tensor([[1.0], [3.0]])}
        torch.testing.assert_close(invoke(context, sim_states=inputs), torch.tensor([False, True]))
        inputs["position"].copy_(torch.tensor([[4.0], [0.0]]))
        torch.testing.assert_close(invoke(context, sim_states=inputs), torch.tensor([True, False]))
        replacement = {"position": torch.tensor([[0.0], [5.0]])}
        torch.testing.assert_close(invoke(_context(), sim_states=replacement), torch.tensor([False, True]))


@pytest.mark.parametrize("kind", ["reward", "termination"])
@pytest.mark.parametrize("compiled", [False, True])
def test_native_keyword_arguments_are_bound_by_name_not_mapping_order(kind: str, compiled: bool) -> None:
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    resolver = RLManagerTermResolver({query: "position"})
    kwargs = {"threshold": 2.0, "values": query}
    if kind == "reward":
        call = resolver.resolve_reward("score", RewardTerm(_query, kwargs=kwargs))
    else:
        call = resolver.resolve_termination("limit", TerminationTerm(_query, kwargs=kwargs))
    invoke = torch.compile(call.invoke, backend="eager", fullgraph=True) if compiled else call.invoke
    torch.testing.assert_close(
        invoke(_context(), sim_states={"position": torch.tensor([[1.0], [3.0]])}), torch.tensor([False, True])
    )


@pytest.mark.parametrize("term_type", [RewardTerm, TerminationTerm])
def test_term_owns_keyword_mapping_and_defaults_are_independent(term_type: type[RewardTerm | TerminationTerm]) -> None:
    kwargs = {"offset": 3.0}
    term = term_type(_defaults, 2.0, kwargs=kwargs)
    kwargs["offset"] = 100.0
    assert term.kwargs == {"offset": 3.0}
    first = term_type(_required, 1.0)
    second = term_type(_required, 1.0)
    assert first.kwargs == second.kwargs == {}
    assert first.kwargs is not second.kwargs


def _required(context: ManagerContext, value: float) -> torch.Tensor:
    return context.env_id * value


def _positional_config(context: ManagerContext, value: float, /) -> torch.Tensor:
    return context.env_id * value


def _untyped(context, value: float = 1.0) -> torch.Tensor:
    return context.env_id * value


def _wrong_context(context: torch.Tensor) -> torch.Tensor:
    return context


def _varargs(context: ManagerContext, *values: float) -> torch.Tensor:
    return context.env_id


def _varkwargs(context: ManagerContext, **values: float) -> torch.Tensor:
    return context.env_id


async def _async_generator(context: ManagerContext):
    yield context.env_id


def _unresolved_annotation(context: ManagerContext, value: "UnknownFunctionalParameter") -> torch.Tensor:  # noqa: F821
    return context.env_id


class _Callable:
    def __call__(self, context: ManagerContext) -> torch.Tensor:
        return context.env_id


@pytest.mark.parametrize("kind", ["reward", "termination"])
@pytest.mark.parametrize(
    ("function", "params", "parameter"),
    [
        (_required, {}, "value"),
        (_positional_config, {"value": 1.0}, "value"),
        (_required, {"value": 1.0, "extra": 2.0}, "extra"),
        (_required, {"context": 1.0, "value": 2.0}, "context"),
        (_required, {"value": object()}, "value"),
        (_required, {"value": [1.0]}, "value"),
        (_required, {"value": {1: 1.0}}, "value"),
        (_async_generator, {}, "func"),
        (_varargs, {}, "values"),
        (_varkwargs, {}, "values"),
        (_Callable(), {}, "func"),
        (partial(_required, value=1.0), {}, "func"),
        (torch.add, {}, "func"),
        (object(), {}, "func"),
        (_required, [], "params"),
        (_required, {1: 2.0}, "params"),
    ],
)
def test_manager_build_errors_identify_term_and_parameter(kind: str, function, params, parameter: str) -> None:
    context = _build_context()
    with pytest.raises((TypeError, ValueError)) as error:
        if kind == "reward":
            cfg = FuncRewardCfg(func=function, params=params, weight=1.0)
            RewardManager({"broken": cfg}, context, context.num_envs)
        else:
            cfg = FuncTerminationCfg(func=function, params=params)
            TerminationManager({"broken": cfg}, context)
    assert f"{kind}.broken" in str(error.value)
    assert parameter in str(error.value)


@pytest.mark.parametrize("kind", ["reward", "termination"])
@pytest.mark.parametrize(
    ("function", "params", "error_type", "message"),
    [
        (_untyped, {}, TypeError, "ManagerContext"),
        (_wrong_context, {}, TypeError, "ManagerContext"),
        (_unresolved_annotation, {"value": 1.0}, NameError, "UnknownFunctionalParameter"),
    ],
)
def test_resolver_validates_function_annotations(kind: str, function, params, error_type, message: str) -> None:
    context = _build_context()
    resolver = RLManagerTermResolver()
    with pytest.raises(error_type, match=message):
        if kind == "reward":
            cfg = FuncRewardCfg(func=function, params=params, weight=1.0)
            term = RewardManager({"broken": cfg}, context, context.num_envs).terms["broken"]
            resolver.resolve_reward("broken", term)
        else:
            cfg = FuncTerminationCfg(func=function, params=params)
            term = TerminationManager({"broken": cfg}, context).terms["broken"]
            resolver.resolve_termination("broken", term)


@configclass
class _ClassRewardCfg(RewardTermCfg):
    def __call__(self, context: BuildContext) -> RewardTerm:
        return RewardTerm(_required, 3.0)


@configclass
class _ClassTerminationCfg(TerminationTermCfg):
    metric: str = ""

    def __call__(self, context: BuildContext) -> TerminationTerm:
        return TerminationTerm(_required, 3.0, metric_names=(self.metric,) if self.metric else ())


def test_functional_and_class_configs_mix_and_same_termination_type_can_repeat() -> None:
    context = _build_context()
    reward = RewardManager(
        {"function": FuncRewardCfg(func=_defaults, weight=1.0), "class": _ClassRewardCfg(weight=1.0)},
        context,
        context.num_envs,
    )
    termination = TerminationManager(
        {
            "function": FuncTerminationCfg(func=_defaults),
            "another_function": FuncTerminationCfg(func=_defaults, params={"scale": 4.0}),
            "class": _ClassTerminationCfg(metric="first"),
            "another_class": _ClassTerminationCfg(metric="second"),
        },
        context,
    )
    assert tuple(reward.terms) == ("function", "class")
    assert tuple(termination.terms) == ("function", "another_function", "class", "another_class")
    assert set(termination.metrics) == {"first", "second"}
    resolver = RLManagerTermResolver()
    for name, term in reward.terms.items():
        expected = torch.tensor([1.0, 3.0]) if name == "function" else torch.tensor([0.0, 3.0])
        torch.testing.assert_close(resolver.resolve_reward(name, term).invoke(_context()), expected)


def _metric_limit(context: ManagerContext, threshold: float) -> torch.Tensor:
    context.metrics["position"][:, 0] = context.env_id.float()
    return context.env_id > threshold


def test_functional_termination_registers_and_writes_metrics() -> None:
    manager = TerminationManager(
        {"limit": FuncTerminationCfg(func=_metric_limit, params={"threshold": 0.5}, metric_names=("position",))},
        _build_context(),
    )
    context = _context()
    context.metrics = manager.metrics
    call = RLManagerTermResolver().resolve_termination("limit", manager.terms["limit"])
    torch.testing.assert_close(call.invoke(context), torch.tensor([False, True]))
    torch.testing.assert_close(manager.metrics["position"], torch.tensor([[0.0], [1.0]]))


@pytest.mark.parametrize("functional", [False, True])
def test_repeated_termination_types_still_reject_duplicate_metrics(functional: bool) -> None:
    first = (
        FuncTerminationCfg(func=_defaults, metric_names=("collision",))
        if functional
        else _ClassTerminationCfg(metric="collision")
    )
    with pytest.raises(ValueError, match="Duplicate.*metric.*collision"):
        TerminationManager(
            {"first": first, "second": _ClassTerminationCfg(metric="collision")},
            _build_context(),
        )


def test_functional_termination_rejects_duplicate_metric_declarations() -> None:
    with pytest.raises(ValueError, match="metric names must be unique"):
        FuncTerminationCfg(func=_defaults, metric_names=("collision", "collision"))(_build_context())


def test_reward_weight_is_required() -> None:
    with pytest.raises(TypeError, match="weight"):
        FuncRewardCfg(func=_defaults)
