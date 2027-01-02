# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Fixed mapping trees bind recursively without exposing declaration objects."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import pytest
import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.resolver import TermCall
from motrix_env_core.manager.terms import canonicalize_term_kwargs
from motrix_env_core.rl.manager.resolver import RLManagerTermResolver
from motrix_env_core.rl.manager.rewards import RewardTerm
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import JointPositionQuery
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import JointPositionWrite


@dataclass(frozen=True)
class _Input(SimModelDeclaration[torch.Tensor]):
    def resolve(self, model, *, context: str) -> torch.Tensor:
        return torch.ones(2, 1)


def _score(ctx: ManagerContext, *, signals: Mapping[str, Mapping[str, torch.Tensor]]) -> torch.Tensor:
    return signals["joint"]["position"] + signals["joint"]["offset"]


@pytest.mark.parametrize("compiled", [False, True])
def test_nested_queries_and_inputs_bind_with_fixed_mapping_snapshot(compiled: bool) -> None:
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    model_input = _Input()
    nested = {"position": query, "offset": model_input}
    params = {"signals": MappingProxyType({"joint": nested})}
    kwargs = canonicalize_term_kwargs(params, context="reward.score")
    nested["position"] = torch.zeros(2, 1)
    resolver = RLManagerTermResolver({query: "q"}, {model_input: torch.ones(2, 1)})
    call = resolver.resolve_reward("score", RewardTerm(_score, kwargs=kwargs))
    invoke = torch.compile(call.invoke, backend="eager", fullgraph=True) if compiled else call.invoke
    inputs = {"q": torch.tensor([[2.0], [4.0]])}
    torch.testing.assert_close(invoke(None, sim_states=inputs), torch.tensor([[3.0], [5.0]]))
    inputs["q"].add_(1)
    torch.testing.assert_close(invoke(None, sim_states=inputs), torch.tensor([[4.0], [6.0]]))
    torch._dynamo.reset()


@pytest.mark.parametrize("value", [{1: torch.ones(1)}, {"child": []}, {"child": object()}])
def test_mapping_rejects_nonstring_keys_and_noncontract_leaves(value) -> None:
    with pytest.raises(TypeError, match="reward.score.*params.*signals"):
        canonicalize_term_kwargs({"signals": value}, context="reward.score")


def test_nested_annotation_failure_reports_full_parameter_path() -> None:
    kwargs = {
        "signals": {"joint": {"position": JointPositionQuery(selection=JointSelector(names=("joint",))), "offset": 2.0}}
    }
    with pytest.raises(TypeError, match=r"reward.score.signals\['joint'\]\['offset'\].*Tensor"):
        RLManagerTermResolver().resolve_reward("score", RewardTerm(_score, kwargs=kwargs))


def _write(ctx: ManagerContext, *, data: dict[str, dict[str, torch.Tensor]]) -> None:
    data["joint"]["target"].fill_(7.0)


@pytest.mark.parametrize("compiled", [False, True])
def test_write_leaves_bind_internal_outputs_without_passing_internal_keyword(compiled: bool) -> None:
    declaration = JointPositionWrite(selection=JointSelector("robot"))
    params = {"data": {"joint": {"target": declaration}}}
    with pytest.raises(TypeError, match="Sim|JointPositionWrite"):
        canonicalize_term_kwargs(params, context="reward.score")
    params = canonicalize_term_kwargs(params, context="event.set", allow_sim_writes=True)
    resolver = RLManagerTermResolver()
    resolver.validate_input_annotation(params["data"], dict[str, dict[str, torch.Tensor]], context="event.set.data")
    call = TermCall(_write, (), kwargs={"data": resolver._resolve_term_arg(params["data"], path="params['data']")})
    invoke = torch.compile(call.invoke, backend="eager", fullgraph=True) if compiled else call.invoke
    outputs = {"params['data']['joint']['target']": torch.zeros(2, 1)}
    invoke(None, sim_writes=outputs)
    torch.testing.assert_close(outputs["params['data']['joint']['target']"], torch.full((2, 1), 7.0))
    torch._dynamo.reset()


_DEFAULT_INPUTS = {"gains": {"kp": None}}


def _default_score(
    ctx: ManagerContext, *, values: Mapping[str, Mapping[str, torch.Tensor]] = _DEFAULT_INPUTS
) -> torch.Tensor:
    return values["gains"]["kp"]


def test_omitted_nested_default_input_is_collected_before_model_compilation() -> None:
    from motrix_env_core.manager.runtime import _collect_model_queries
    from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
    from motrix_env_core.rl.manager.rewards import FuncRewardCfg
    from motrix_env_core.sim.model import ActuatorKpQuery
    from motrix_env_core.sim.selection.actuator import ActuatorSelector

    query = ActuatorKpQuery(ActuatorSelector(names=("motor",)))
    _DEFAULT_INPUTS["gains"]["kp"] = query
    try:
        cfg = ManagerBasedRLEnvCfg(rewards={"score": FuncRewardCfg(func=_default_score, weight=1.0)})
        assert query in _collect_model_queries(cfg, {})
    finally:
        _DEFAULT_INPUTS["gains"]["kp"] = None


def _reset_write(ctx: ManagerContext, env_ids: torch.Tensor, *, data: Mapping[str, torch.Tensor]) -> None:
    data["target"].copy_(env_ids[:, None])


def test_functional_reset_resolver_binds_nested_write_without_native_third_parameter() -> None:
    from motrix_env_core.manager.reset import SimResetTerm
    from motrix_env_core.manager.resolver import ManagerProgramResolver, ManagerTermResolver

    write = JointPositionWrite(selection=JointSelector("robot"))
    key = "params['data']['target']"
    term = SimResetTerm(_reset_write, writes={key: write}, kwargs={"data": {"target": write}})
    resolver = ManagerProgramResolver(read_views={}, term_resolver=ManagerTermResolver())
    reset = resolver._resolve_sim_resets({"set": term})[0]
    outputs = {key: torch.zeros(2, 1)}
    reset.call.invoke(None, torch.tensor([3, 7]), sim_writes=outputs)
    torch.testing.assert_close(outputs[key], torch.tensor([[3.0], [7.0]]))
