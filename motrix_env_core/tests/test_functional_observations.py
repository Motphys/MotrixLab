# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Return-style observations share native publication and ownership contracts."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import pytest
import torch
from test_functional_terms import _build_context, _context
from test_manager_env import _CounterCommandCfg, _ManagerEnvCfg, _TestActionCfg
from test_manager_sim_backend import _FakeManagerCfg
from test_observation_postprocessing import _SourceCfg

from motrix_env_core.array.env import EnvObs
from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import build_action
from motrix_env_core.manager.commands import CommandCfg, CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.executor import TorchManagerExecutor
from motrix_env_core.manager.observations import FuncObservationCfg, ObsTerm
from motrix_env_core.manager.resolver import ManagerTermResolver, ObservationTermCall, infer_observation_size
from motrix_env_core.mdp.observations import (
    actions_obs,
    body_angular_velocity_obs,
    body_joint_pos_rel_obs,
    body_joint_vel_obs,
    body_linear_velocity_obs,
    body_projected_gravity_obs,
    command_obs,
)
from motrix_env_core.sim.read import BodyJointPositionQuery, JointPositionQuery, SimDataQuery
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector


@pytest.fixture(params=[False, True], ids=["eager", "fullgraph-eager"])
def cheap_compile(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    # Each test owns a different fixed program over the same production kernel code.
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: compile_torch(fn, backend="eager", fullgraph=True) if request.param else fn,
    )


def _alias(ctx: ManagerContext, *, source: torch.Tensor) -> torch.Tensor:
    return source


def _affine(ctx: ManagerContext, /, gain: float = 2.0, *, bias: float = 1.0) -> torch.Tensor:
    return (ctx.env_id[:, None] * gain + bias).to(torch.float32)


def _make_env(terms: dict, *, num_envs: int = 2) -> ManagerEnv:
    env = ManagerEnv(_ManagerEnvCfg(observations={"policy": terms}, rewards={}, terminations={}), num_envs=num_envs)
    env.physics_step = lambda: None
    env.initialize()
    return env


def test_mixed_native_functional_history_preview_and_alias_safety(cheap_compile: None) -> None:
    source = torch.tensor([[-2.0, 0.25], [0.5, 2.0]])
    env = _make_env(
        {
            "native": _SourceCfg(source=source, scale=2.0),
            "returned": FuncObservationCfg(
                func=_alias, params={"source": source}, clip=(-1.0, 1.0), scale=-3.0, history_length=2
            ),
            "defaults": FuncObservationCfg(func=_affine),
        }
    )
    first = torch.tensor([[3.0, -0.75], [-1.5, -3.0]])
    torch.testing.assert_close(env.state.obs.policy[:, :2], source * 2)
    torch.testing.assert_close(env.state.obs.policy[:, 2:6], first.repeat(1, 2))
    torch.testing.assert_close(env.state.obs.policy[:, 6:], torch.tensor([[1.0], [3.0]]))
    source.copy_(torch.tensor([[0.25, -0.5], [-0.25, 0.5]]))
    original = source.clone()
    second = torch.tensor([[-0.75, 1.5], [0.75, -1.5]])
    held = env.state.obs.policy.clone()
    preview = env._observation_manager.preview(torch.tensor([1]))
    torch.testing.assert_close(preview.obs.policy[:, 2:6], torch.cat((first[[1]], second[[1]]), dim=1))
    torch.testing.assert_close(env.state.obs.policy, held)
    state = env.step(torch.zeros(2, 1))
    torch.testing.assert_close(state.obs.policy[:, 2:6], torch.cat((first, second), dim=1))
    torch.testing.assert_close(source, original, rtol=0, atol=0)
    saved = preview.obs.policy.clone()
    env.reset(torch.tensor([0]))
    env.reset_observation(env.state, env_ids=torch.tensor([0]))
    torch.testing.assert_close(env.state.obs.policy[0, 2:6], second[0].repeat(2))
    torch.testing.assert_close(preview.obs.policy, saved)


@pytest.mark.parametrize("compiled", [False, True])
def test_keyword_query_rebinds_live_context_without_mutating_query_input(compiled: bool) -> None:
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    term = FuncObservationCfg(func=_alias, params={"source": query})(_build_context())
    call = ManagerTermResolver({query: "position"}).resolve_observation("policy", "query", term)
    observe = torch.compile(call.invoke, backend="eager", fullgraph=True) if compiled else call.invoke
    context = _context()
    inputs = {"position": torch.tensor([[1.0], [3.0]])}
    out = observe(context, sim_states=inputs)
    torch.testing.assert_close(out, torch.tensor([[1.0], [3.0]]))
    inputs["position"].copy_(torch.tensor([[4.0], [-2.0]]))
    out = observe(context, sim_states=inputs)
    torch.testing.assert_close(out, torch.tensor([[4.0], [-2.0]]))


def test_environment_collects_queries_from_functional_keyword_params(cheap_compile: None) -> None:
    query = BodyJointPositionQuery(selection=BodySelector("robot"))
    cfg = _FakeManagerCfg(
        observations={"policy": {"returned": FuncObservationCfg(func=_alias, params={"source": query}, scale=2.0)}},
        rewards={},
        terminations={},
    )
    env = ManagerEnv(cfg, num_envs=2, backend="fake-manager")
    env.initialize()
    torch.testing.assert_close(env.state.obs.policy, env.sim.dof_pos * 2.0)
    env.sim.dof_pos.add_(0.25)
    env._refresh_sim_reads()
    env.compute_observation(env.state)
    torch.testing.assert_close(env.state.obs.policy, env.sim.dof_pos * 2.0)


_DEFAULT = torch.tensor([[2.0], [3.0]])


def _default_tensor(ctx: ManagerContext, *, source: torch.Tensor = _DEFAULT) -> torch.Tensor:
    return source


def test_default_tensors_and_params_are_independent_per_build() -> None:
    cfg = FuncObservationCfg(func=_default_tensor)
    first, second = cfg(_build_context()), cfg(_build_context())
    first.kwargs["source"].add_(10)
    calls = [ManagerTermResolver().resolve_observation("policy", "default", term) for term in (first, second)]
    outputs = [call.invoke(_context()) for call in calls]
    torch.testing.assert_close(outputs[0], torch.tensor([[12.0], [13.0]]))
    torch.testing.assert_close(outputs[1], _DEFAULT)
    torch.testing.assert_close(_DEFAULT, torch.tensor([[2.0], [3.0]]))
    first_cfg = FuncObservationCfg(func=_affine)
    second_cfg = FuncObservationCfg(func=_affine)
    first_cfg.params["gain"] = 100.0
    term = second_cfg(_build_context())
    second_cfg.params["gain"] = 200.0
    out = ManagerTermResolver().resolve_observation("policy", "bound", term).invoke(_context())
    torch.testing.assert_close(out, torch.tensor([[1.0], [3.0]]))


def test_named_action_and_command_observations_follow_live_state(cheap_compile: None) -> None:
    env = _make_env(
        {
            "action": FuncObservationCfg(func=actions_obs, params={"action_name": "test"}),
            "command": FuncObservationCfg(func=command_obs, params={"command_name": "counter"}),
        }
    )
    torch.testing.assert_close(env.state.obs.policy[:, 0], torch.zeros(2))
    torch.testing.assert_close(env.state.obs.policy[:, 1], torch.full((2,), -1.0))
    actions = torch.tensor([[0.25], [-0.5]])
    state = env.step(actions)
    torch.testing.assert_close(state.obs.policy[:, :1], actions)
    torch.testing.assert_close(state.obs.policy[:, 1:], env.command_terms["counter"].command)
    env.reset(torch.tensor([1]))
    env.reset_observation(env.state, env_ids=torch.tensor([1]))
    torch.testing.assert_close(env.state.obs.policy[1], torch.tensor([0.0, -1.0]))
    torch.testing.assert_close(env.state.obs.policy[0, :1], actions[0])


@pytest.mark.parametrize(
    "func,params,expected",
    [
        (body_joint_vel_obs, {"dof_vel": torch.tensor([[1.0, -2.0]])}, [[1.0, -2.0]]),
        (
            body_joint_pos_rel_obs,
            {"joint_pos": torch.tensor([[1.0, -2.0]]), "defaults": torch.tensor([0.5, -1.0], dtype=torch.float64)},
            [[0.5, -1.0]],
        ),
        (
            body_linear_velocity_obs,
            {"base_quat": torch.tensor([[0.0, 0.0, 1.0, 0.0]]), "linear_velocity": torch.tensor([[1.0, 2.0, 3.0]])},
            [[-1.0, -2.0, 3.0]],
        ),
        (
            body_angular_velocity_obs,
            {"base_quat": torch.tensor([[0.0, 0.0, 1.0, 0.0]]), "angular_velocity": torch.tensor([[1.0, 2.0, 3.0]])},
            [[-1.0, -2.0, 3.0]],
        ),
        (body_projected_gravity_obs, {"base_quat": torch.tensor([[0.0, 1.0, 0.0, 0.0]])}, [[0.0, 0.0, 1.0]]),
    ],
)
def test_robot_observation_functions_bind_numeric_inputs(
    func: Callable, params: dict[str, torch.Tensor], expected: list[list[float]]
) -> None:
    originals = {name: value.clone() for name, value in params.items()}
    term = FuncObservationCfg(func=func, params=params)(_build_context())
    call = ManagerTermResolver().resolve_observation("policy", "robot", term)
    output = call.invoke(_context())
    torch.testing.assert_close(output, torch.tensor(expected))
    for name, value in params.items():
        torch.testing.assert_close(value, originals[name])


def test_functional_config_executes_postprocessing(cheap_compile: None) -> None:
    cfg = FuncObservationCfg(func=_affine, params={"gain": 4.0, "bias": -1.0}, clip=(-0.5, 2.0), scale=2.0)
    env = _make_env({"signal": cfg})
    torch.testing.assert_close(env.state.obs.policy, torch.tensor([[-1.0], [4.0]]))


def _bound_inputs(ctx: ManagerContext, static: torch.Tensor, *, position: torch.Tensor) -> torch.Tensor:
    return torch.cat((position, ctx.actions["test"].current(), ctx.commands["counter"].command, static), dim=1)


def test_inference_uses_bound_queries_action_command_and_static_tensor_dimensions() -> None:
    context = _context()
    build = _build_context()
    cfg = _TestActionCfg()
    space = cfg.action_space(model={})
    context.actions = {"test": build_action(cfg, build, model={}, name="test", space=space)}
    context.commands = {"counter": _CounterCommandCfg()(build)}
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    static = torch.zeros(2, 4)
    call = ManagerTermResolver({query: "position"}).resolve_observation(
        "policy", "bound", ObsTerm(_bound_inputs, static, kwargs={"position": query})
    )
    inputs = {"position": torch.tensor([[1.0], [3.0]])}
    assert infer_observation_size(call, context, sim_states=inputs) == 7
    assert call.invoke(context, sim_states=inputs).shape == (2, 7)


def test_inference_uses_real_tensors_without_grad_or_consuming_rng() -> None:
    context = _context()
    # A non-leaf closure tensor cannot be deep-copied, and must remain usable.
    source = torch.ones(2, 3, requires_grad=True) * 2.0

    def observe(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
        assert not torch.is_grad_enabled()
        assert ctx is context
        assert type(position) is torch.Tensor
        assert type(source) is torch.Tensor
        return torch.cat((position, source), dim=1) + torch.rand_like(source[:, :1])

    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    inputs = {"position": torch.tensor([[1.0], [3.0]])}
    call = ManagerTermResolver({query: "position"}).resolve_observation("policy", "random", ObsTerm(observe, query))
    rng = torch.get_rng_state().clone()
    assert infer_observation_size(call, context, sim_states=inputs) == 4
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.is_grad_enabled()
    torch.testing.assert_close(source, torch.full((2, 3), 2.0))


def _data_dependent_shape(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
    return position[position[:, 0] > 0]


def test_inference_accepts_data_dependent_operations_when_output_obeys_batch_contract() -> None:
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    call = ManagerTermResolver({query: "position"}).resolve_observation(
        "policy", "dynamic", ObsTerm(_data_dependent_shape, query)
    )
    assert infer_observation_size(call, _context(), sim_states={"position": torch.tensor([[1.0], [3.0]])}) == 1


def test_inference_rejects_data_dependent_output_with_wrong_batch_size() -> None:
    context = _context()
    inputs = {"position": torch.tensor([[-1.0], [3.0]])}
    query = JointPositionQuery(selection=JointSelector(names=("joint",)))
    call = ManagerTermResolver({query: "position"}).resolve_observation(
        "policy", "dynamic", ObsTerm(_data_dependent_shape, query)
    )
    with pytest.raises(ValueError, match="policy.dynamic"):
        infer_observation_size(call, context, sim_states=inputs)


@dataclass(frozen=True, slots=True)
class _ResetCommand(CommandTerm):
    derived: torch.Tensor

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        self.command[env_ids] = torch.rand(len(env_ids), 1)

    def update(self, ctx: ManagerContext) -> None:
        self.derived.copy_(self.command + self.sim["dof_pos"][:, :1])

    def advance(self, ctx: ManagerContext) -> None:
        pass


@configclass
class _ResetCommandCfg(CommandCfg):
    @property
    def simbinding(self) -> dict[str, SimDataQuery]:
        return {"dof_pos": BodyJointPositionQuery(selection=BodySelector("robot"))}

    def __call__(self, ctx: BuildContext) -> CommandTerm:
        return _ResetCommand(
            command=torch.zeros(ctx.num_envs, 1),
            derived=torch.zeros(ctx.num_envs, 1),
        )


def test_initialize_probes_real_reset_once_and_reuses_program_on_reinitialize(
    cheap_compile: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from motrix_env_core.manager import resolver

    closure = torch.ones(2, 1, requires_grad=True) * 2.0

    def observe(ctx: ManagerContext, dof_pos: torch.Tensor) -> torch.Tensor:
        return torch.cat((ctx.commands["sample"].derived, dof_pos, closure), dim=1)

    probed: list[torch.Tensor] = []
    infer = resolver.infer_observation_size

    def capture_probe(
        call: ObservationTermCall, context: ManagerContext, *, sim_states: Mapping[str, torch.Tensor] | None = None
    ) -> int:
        probed.append(context.commands["sample"].derived.clone())
        return infer(call, context, sim_states=sim_states)

    monkeypatch.setattr(resolver, "infer_observation_size", capture_probe)
    rng = torch.get_rng_state().clone()
    expected_commands = [torch.rand(2, 1), torch.rand(2, 1)]
    expected_rng = torch.get_rng_state().clone()
    torch.set_rng_state(rng)
    cfg = _FakeManagerCfg(
        commands={"sample": _ResetCommandCfg()},
        observations={
            "policy": {
                "reset": FuncObservationCfg(
                    func=observe,
                    params={"dof_pos": BodyJointPositionQuery(selection=BodySelector("robot"))},
                    history_length=3,
                )
            }
        },
        rewards={},
        terminations={},
    )
    env = ManagerEnv(cfg, num_envs=2, backend="fake-manager")
    assert env.sim.reset_calls == []
    assert probed == []
    assert torch.equal(torch.get_rng_state(), rng)
    with pytest.raises(RuntimeError, match="initialize"):
        _ = env.state
    with pytest.raises(RuntimeError, match="initialize"):
        _ = env.observation_spec
    with pytest.raises(RuntimeError, match="initialize"):
        _ = env.observation_groups

    for index in range(2):
        state = env.initialize()
        assert len(env.sim.reset_calls) == index + 1
        assert len(probed) == 1
        expected = torch.cat((expected_commands[index] + 0.5, env.sim.dof_pos, closure.detach()), dim=1)
        torch.testing.assert_close(state.obs.policy, expected.repeat(1, 3))
        torch.testing.assert_close(state.episode_steps, torch.zeros(2, dtype=torch.long))
        if index == 0:
            torch.testing.assert_close(probed[0], expected[:, :1])
            program = env._compiled_manager_program
            buffers = env._kernel_buffers
            spec = env.observation_spec
        else:
            assert env._compiled_manager_program is program
            assert env._kernel_buffers is buffers
            assert env.observation_spec is spec
    assert torch.equal(torch.get_rng_state(), expected_rng)


def _wrong_type(ctx: ManagerContext) -> torch.Tensor:
    return 1.0


def _wrong_shape(ctx: ManagerContext, *, shape: tuple[int, ...]) -> torch.Tensor:
    return torch.zeros(shape)


@pytest.mark.parametrize("shape", [(2,), (1, 1), (2, 0), (2, 1, 1)])
def test_return_shape_requires_batch_rank_two_and_positive_width(shape: tuple[int, ...]) -> None:
    term = FuncObservationCfg(func=_wrong_shape, params={"shape": shape})(_build_context())
    call = ManagerTermResolver().resolve_observation("policy", "wrong", term)
    with pytest.raises(ValueError, match="policy.wrong"):
        infer_observation_size(call, _context())


def test_return_must_be_tensor_even_when_annotation_claims_tensor() -> None:
    term = FuncObservationCfg(func=_wrong_type)(_build_context())
    with pytest.raises(TypeError, match="policy.wrong.*torch.Tensor"):
        infer_observation_size(ManagerTermResolver().resolve_observation("policy", "wrong", term), _context())


def _missing_context(ctx) -> torch.Tensor:
    return torch.zeros(2, 1)


def _missing_return(ctx: ManagerContext):
    return torch.zeros(2, 1)


@pytest.mark.parametrize(
    "func,match", [(_missing_context, "first parameter"), (_missing_return, "annotate its return")]
)
def test_resolver_requires_context_and_tensor_return_annotations(func: Callable, match: str) -> None:
    term = FuncObservationCfg(func=func)(_build_context())
    with pytest.raises(TypeError, match=match):
        ManagerTermResolver().resolve_observation("policy", "invalid", term)


@pytest.mark.slow
def test_real_inductor_mixed_group_alias_and_inplace_updates_compile_once(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    from torch._dynamo.backends.registry import lookup_backend

    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    source = torch.tensor([[-2.0, 0.25], [0.5, 2.0]])
    env = _make_env(
        {
            "native": _SourceCfg(source=source, scale=2.0),
            "returned": FuncObservationCfg(func=_alias, params={"source": source}, clip=(-1.0, 1.0), scale=-3.0),
        }
    )
    count = 0

    def backend(graph: torch.fx.GraphModule, inputs: list[torch.Tensor]) -> Callable:
        nonlocal count
        count += 1
        return lookup_backend("inductor")(graph, inputs)

    monkeypatch.setattr(
        torch, "compile", lambda fn, **kwargs: compile_torch(fn, backend=backend, fullgraph=True, dynamic=False)
    )
    runtime = TorchManagerExecutor(
        env._compiled_manager_program,
        reward_weights=env._torch_executor.reward_weights,
        action_manager=env._action_manager,
        event_manager=env._event_manager,
        observation_manager=env._observation_manager,
    )
    output = EnvObs({"policy": torch.empty(2, 4)})
    for shift in (0.0, 0.2, -0.5, 0.7):
        source.add_(shift)
        original = source.clone()
        runtime.observe(output)
        torch.testing.assert_close(output.policy, torch.cat((source * 2, source.clamp(-1, 1) * -3), dim=1))
        torch.testing.assert_close(source, original, rtol=0, atol=0)
    assert count == 1
