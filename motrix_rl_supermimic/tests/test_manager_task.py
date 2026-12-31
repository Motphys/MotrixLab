# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Imagination selects existing Manager numerical calls, not lifecycle hooks."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import gymnasium as gym
import pytest
import torch
from motrix_rl_supermimic.env import SuperMimicEnvCfg
from motrix_rl_supermimic.imagination import (
    ImaginationCfg,
    ImaginationContextFactory,
    ImaginationTerm,
)
from motrix_rl_supermimic.imagined_task import ImaginedTask, ObservationHeadCall
from motrix_rl_supermimic.world_context import WorldContext, WorldContextTerm, WorldContextTermCfg
from motrix_rl_supermimic.world_state import EuclideanState, StateTerm, StateTermCfg, WorldStateManager

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import ManagerObservationGroupCfg, ObservationTermCfg, ObsTerm
from motrix_env_core.rl.manager.rewards import RewardTerm, RewardTermCfg
from motrix_env_core.rl.manager.terminations import TerminationTerm, TerminationTermCfg
from motrix_env_core.sim.model import ActuatorControlRangeQuery, SimModelDeclaration
from motrix_env_core.sim.read import DofPositionQuery, JointPositionQuery, SimDataQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import CtrlTargetsWrite, SimWrite

STATE_QUERY = DofPositionQuery()
AGENT_QUERY = JointPositionQuery(selection=JointSelector(entity=None, names=("agent",)))
OBJECT_QUERY = JointPositionQuery(selection=JointSelector(entity=None, names=("object",)))


def capture_context(ctx: ManagerContext, out: torch.Tensor) -> None:
    out.copy_(ctx.commands["reference"].context)


def capture_state(state: torch.Tensor) -> torch.Tensor:
    return state


class SimStateTerm(EuclideanState):
    def views(self, state: torch.Tensor) -> Mapping[SimDataQuery, torch.Tensor]:
        return {STATE_QUERY: state}


def state_term(representation: EuclideanState) -> StateTerm:
    return StateTerm(capture_state, STATE_QUERY, representation=representation)


def policy(ctx: ManagerContext, state: torch.Tensor) -> torch.Tensor:
    return torch.cat((state[:, :1], ctx.actions["action"].current()), -1)


def value(ctx: ManagerContext, state: torch.Tensor) -> torch.Tensor:
    return state[:, :1] + ctx.commands["reference"].context


def reward(ctx: ManagerContext, state: torch.Tensor) -> torch.Tensor:
    action = ctx.actions["action"]
    return state.square().sum(-1) - (action.current() - action.previous()).square().sum(-1)


def soft(ctx: ManagerContext, state: torch.Tensor) -> torch.Tensor:
    return state[:, 0].sigmoid()


def goal(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["reference"].frame[:, None].expand(-1, 3)


class FixtureImagination(ImaginationTerm):
    def initial_state(self, frame: torch.Tensor) -> torch.Tensor:
        return frame.new_zeros((frame.numel(), 4), dtype=torch.float32)

    def goals(self, frame: torch.Tensor) -> torch.Tensor:
        return torch.ones(frame.numel(), 3)

    def valid_starts(self, frame: torch.Tensor, horizon: int) -> torch.Tensor:
        return torch.ones_like(frame, dtype=torch.bool)


class SimViewTerm(SimStateTerm):
    def views(self, state: torch.Tensor) -> Mapping[SimDataQuery, torch.Tensor]:
        return {self.query: state}


@configclass
class _FixtureImaginationCfg(ImaginationCfg):
    def __call__(self, ctx: BuildContext) -> ImaginationTerm:
        return FixtureImagination()


@configclass
class _FixtureStateCfg(StateTermCfg):
    term: StateTerm = None

    def __call__(self, ctx: BuildContext) -> StateTerm:
        return self.term


@configclass
class _ReferenceContextCfg(WorldContextTermCfg):
    def __call__(self, ctx: BuildContext) -> WorldContextTerm:
        return WorldContextTerm(1, capture_context, (0.0,), (1.0,))


@configclass(kw_only=True)
class _ObsCfg(ObservationTermCfg):
    size: int
    fn: Callable
    physical: bool = True

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(self.fn, DofPositionQuery()) if self.physical else ObsTerm(self.fn)


@configclass
class _RewardCfg(RewardTermCfg):
    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(reward, DofPositionQuery())


@configclass
class _SoftCfg(TerminationTermCfg):
    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(soft, DofPositionQuery())


@configclass
class _OneDofActionCfg(ActionCfg):
    actuators: ActuatorSelector | None = None

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, (1,))

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        return _OneDofAction()


@dataclass(frozen=True)
class _OneDofAction(ActionTerm):
    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        raise AssertionError("Imagined rollouts must not process physical actions")


@configclass
class _PolicyGroupCfg(ManagerObservationGroupCfg):
    terms: dict[str, ObservationTermCfg] = {
        "task": _ObsCfg(size=2, fn=policy),
    }


@configclass
class _ValueGroupCfg(ManagerObservationGroupCfg):
    terms: dict[str, ObservationTermCfg] = {
        "task": _ObsCfg(size=1, fn=value),
    }


@configclass
class _GoalGroupCfg(ManagerObservationGroupCfg):
    terms: dict[str, ObservationTermCfg] = {
        "task": _ObsCfg(size=3, fn=goal, physical=False),
    }


@configclass
class FixtureTaskCfg(SuperMimicEnvCfg):
    world_model_state: dict[str, StateTermCfg] = {"state": _FixtureStateCfg(term=None)}
    world_model_context: dict[str, WorldContextTermCfg] = {"reference": _ReferenceContextCfg()}
    imagination: ImaginationCfg = _FixtureImaginationCfg()
    soft_termination: TerminationTermCfg = _SoftCfg()
    goal_frames: int = 3
    ctrl_dt: float = 0.02

    def __post_init__(self) -> None:
        self.actions = {"action": _OneDofActionCfg()}
        self.observations = {
            "policy": _PolicyGroupCfg(),
            "value": _ValueGroupCfg(),
            "goal": _GoalGroupCfg(),
        }
        self.rewards = {"task": _RewardCfg(weight=3.0)}


def test_imagined_task_rejects_unbound_shared_data() -> None:
    from motrix_env_core.manager.shared import SharedDataCfg

    @configclass
    class BiasCfg(SharedDataCfg):
        def __call__(self, ctx: BuildContext) -> torch.Tensor:
            return torch.zeros(ctx.num_envs, 1)

    cfg = FixtureTaskCfg(shared={"bias": BiasCfg()})
    with pytest.raises(ValueError, match="does not support shared data"):
        ImaginedTask(cfg.for_imagined(), "cpu")


def make_task(world_state: WorldStateManager | None = None) -> ImaginedTask:
    state = state_term(SimStateTerm(4)) if world_state is None else world_state.terms["state"]
    cfg = replace(FixtureTaskCfg(), world_model_state={"state": _FixtureStateCfg(term=state)})
    return ImaginedTask(cfg.for_imagined(), "cpu")


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        (DofPositionQuery(), "simulator Query is unavailable"),
        (ActuatorControlRangeQuery(), "model input requires a compiled scene model"),
    ],
)
def test_imagined_action_rejects_captured_simulator_dependencies(
    declaration: SimModelDeclaration | SimDataQuery, message: str
) -> None:
    @configclass
    class DependentActionCfg(_OneDofActionCfg):
        @property
        def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery]:
            return {"dependency": declaration}

        def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
            raise AssertionError("Unsupported dependencies must be rejected before building the action space")

        def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
            raise AssertionError("Unsupported dependencies must be rejected before building the action")

    cfg = replace(FixtureTaskCfg(), world_model_state={"state": _FixtureStateCfg(term=state_term(SimStateTerm(4)))})
    cfg.actions = {"action": DependentActionCfg()}
    with pytest.raises(ValueError, match=f"imagination.action.action.dependency: {message}"):
        ImaginedTask(cfg, "cpu")


def test_imagined_action_writes_do_not_allocate_fake_simulator_buffers() -> None:
    terms: list[ActionTerm] = []

    @configclass
    class OutputActionCfg(_OneDofActionCfg):
        @property
        def simbinding(self) -> dict[str, SimWrite]:
            return {"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))}

        def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
            return gym.spaces.Box(-1.0, 1.0, (2,))

        def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
            assert ctx.cfg is cfg and ctx.num_envs == 1 and ctx.model is None
            assert model == {}
            term = _OneDofAction()
            terms.append(term)
            return term

    cfg = replace(FixtureTaskCfg(), world_model_state={"state": _FixtureStateCfg(term=state_term(SimStateTerm(4)))})
    cfg.actions = {"action": OutputActionCfg()}
    task = ImaginedTask(cfg, "cpu")
    assert task.heads.action_dim == 2
    assert len(terms) == 1
    assert terms[0].sim == {}
    assert terms[0].current().shape == (1, 2)


@pytest.mark.parametrize("kind", ["mixed", "term_major", "goal_history", "goal_nonflat"])
def test_imagined_task_rejects_unsupported_temporal_layouts(kind: str) -> None:
    cfg = replace(FixtureTaskCfg(), world_model_state={"state": _FixtureStateCfg(term=state_term(SimStateTerm(4)))})
    if kind == "mixed":

        @configclass
        class MixedPolicy(ManagerObservationGroupCfg):
            terms: dict[str, ObservationTermCfg] = {
                "current": _ObsCfg(size=2, fn=policy),
                "temporal": _ObsCfg(size=2, fn=policy, history_length=3),
            }

        cfg.observations["policy"] = MixedPolicy()
        message = "multi-term history"
    elif kind == "term_major":

        @configclass
        class TermMajorPolicy(ManagerObservationGroupCfg):
            history_length: int = 3
            terms: dict[str, ObservationTermCfg] = {
                "first": _ObsCfg(size=2, fn=policy),
                "second": _ObsCfg(size=1, fn=value),
            }

        cfg.observations["policy"] = TermMajorPolicy()
        message = "term-major"
    elif kind == "goal_history":
        cfg.observations["goal"].terms["task"].history_length = 2
        message = "goal observation"
    else:
        cfg.observations["goal"].terms["task"].history_length = 1
        cfg.observations["goal"].terms["task"].flatten_history_dim = False
        message = "goal observation"
    with pytest.raises(ValueError, match=message):
        ImaginedTask(cfg.for_imagined(), "cpu")


def test_observation_probe_uses_task_owned_physical_state_and_context_center(monkeypatch: pytest.MonkeyPatch) -> None:
    def initial_state(self: FixtureImagination, frame: torch.Tensor) -> torch.Tensor:
        return torch.ones(frame.numel(), 4, device=frame.device)

    def physical_policy(ctx: ManagerContext, state: torch.Tensor) -> torch.Tensor:
        # A valid physical domain is task-owned, not a framework zero tensor.
        if bool((state <= 0).any()):
            raise ValueError("physical state must be positive")
        if bool((ctx.commands["reference"].context != 2).any()):
            raise ValueError("context must start at its configured center")
        return policy(ctx, state)

    monkeypatch.setattr(FixtureImagination, "initial_state", initial_state)
    cfg = replace(
        FixtureTaskCfg(),
        world_model_state={"state": _FixtureStateCfg(term=state_term(SimStateTerm(4)))},
        world_model_context={"reference": _ReferenceContextCfg()},
    )
    cfg.observations["policy"].terms["task"] = _ObsCfg(size=2, fn=physical_policy)

    @configclass
    class CenteredContextCfg(WorldContextTermCfg):
        def __call__(self, ctx: BuildContext) -> WorldContextTerm:
            return WorldContextTerm(1, capture_context, (2.0,), (1.0,))

    cfg.world_model_context["reference"] = CenteredContextCfg()
    task = ImaginedTask(cfg, "cpu")
    assert task.heads.observation_dim == 2


def test_runtime_slices_named_physical_inputs_and_preserves_all_gradients() -> None:
    class AgentTerm(SimViewTerm):
        query = AGENT_QUERY

    class ObjectTerm(SimViewTerm):
        query = OBJECT_QUERY

    world_state = WorldStateManager(
        {
            "agent": state_term(AgentTerm(2)),
            "object": state_term(ObjectTerm(3)),
        }
    )
    world_context = WorldContext(
        {
            "terrain": WorldContextTerm(1, capture_context, (0.0,), (1.0,)),
            "goal": WorldContextTerm(2, capture_context, (1.0, 2.0), (2.0, 3.0)),
        }
    )
    runtime = ImaginationContextFactory(
        FixtureImagination(), world_state, world_context, {"legs": slice(0, 2), "arms": slice(2, 3)}, 0.06, "reference"
    )
    state = torch.randn(2, 3, 5, requires_grad=True)
    context = torch.randn(2, 3, 3, requires_grad=True)
    action = torch.randn(2, 3, 3, requires_grad=True)
    previous = torch.randn(2, 3, 3, requires_grad=True)
    ctx = runtime.context(torch.arange(6).reshape(2, 3), state=state, xi=context, action=action, previous=previous)
    torch.testing.assert_close(ctx.sim_states[runtime.query_keys[AGENT_QUERY]], state.reshape(6, 5)[:, :2])
    torch.testing.assert_close(ctx.sim_states[runtime.query_keys[OBJECT_QUERY]], state.reshape(6, 5)[:, 2:])
    reference = ctx.context.commands["reference"]
    torch.testing.assert_close(reference.context, context.reshape(6, 3))
    torch.testing.assert_close(reference.frame, torch.arange(6))
    torch.testing.assert_close(reference.command, torch.ones(6, 3))
    assert ctx.sim_states[runtime.query_keys[AGENT_QUERY]].data_ptr() == state.data_ptr()
    assert ctx.sim_states[runtime.query_keys[OBJECT_QUERY]].data_ptr() == state.reshape(6, 5)[:, 2:].data_ptr()
    assert reference.context.data_ptr() == context.data_ptr()
    for name, part in runtime.action_slices.items():
        assert isinstance(ctx.context.actions[name], ActionTerm)
        torch.testing.assert_close(ctx.context.actions[name].current(), action.reshape(6, 3)[:, part])
        torch.testing.assert_close(ctx.context.actions[name].previous(), previous.reshape(6, 3)[:, part])
    loss = sum(value.sum() for value in ctx.sim_states.values())
    loss += ctx.context.commands["reference"].context.sum()
    loss += sum((term.current() * 2 + term.previous() * 3).sum() for term in ctx.context.actions.values())
    gradients = torch.autograd.grad(loss, (state, context, action, previous))
    for gradient, variable, scale in zip(gradients, (state, context, action, previous), (1, 1, 2, 3), strict=True):
        torch.testing.assert_close(gradient, torch.full_like(variable, scale))
    assert ctx.context.dt == 0.06
    assert len(ctx.context.metrics) == 0
    assert not ctx.context.terminated.any() and not ctx.context.sim_reset_requested.any()


def test_configured_observation_noise_is_shared_once_by_real_and_imagined_dispatch() -> None:
    from motrix_env_core.manager.resolver import ManagerTermResolver

    task = make_task()
    state, frame = torch.randn(3, 4), torch.arange(3)
    previous, context = torch.ones(3, 1), torch.zeros(3, 1)
    ctx = make_task().contexts.context(frame, state=state, action=previous, previous=previous, xi=context)
    clean = task.heads.observation(
        task.contexts.context(frame, state=state, action=previous, previous=previous, xi=context)
    )
    rng = torch.random.get_rng_state()

    def noisy_policy(ctx: ManagerContext, state: torch.Tensor) -> torch.Tensor:
        return policy(ctx, state) + 2

    call = ManagerTermResolver(task.contexts.query_keys).resolve_observation(
        "policy", "noisy", ObsTerm(noisy_policy, DofPositionQuery())
    )
    out = call.invoke(ctx.context, sim_states=ctx.sim_states)
    torch.testing.assert_close(out, clean + 2)
    task.heads.policy_call = ObservationHeadCall(((call, 2),), 2)
    predicted = state.clone().requires_grad_(True)
    torch.testing.assert_close(
        task.heads.observation(
            task.contexts.context(frame, state=predicted, action=previous, previous=previous, xi=context)
        ),
        out,
    )
    gradient = torch.autograd.grad(
        task.heads.observation(
            task.contexts.context(frame, state=predicted, action=previous, previous=previous, xi=context)
        ).sum(),
        predicted,
    )[0]
    expected_gradient = torch.zeros_like(predicted)
    expected_gradient[:, 0] = 1
    torch.testing.assert_close(gradient, expected_gradient)
    torch.testing.assert_close(torch.random.get_rng_state(), rng)


def test_resolved_numerical_calls_share_real_dispatch_and_reward_units() -> None:
    task = make_task()
    # The resolved calls wrap the assembled group dispatch, so heads and raw
    # call invocations share one code path; the behavioral checks below
    # cover the shared-dispatch contract.
    state, action, previous = torch.randn(4, 4), torch.randn(4, 1), torch.randn(4, 1)
    context, frame = torch.randn(4, 1), torch.arange(4)
    real = make_task().contexts.context(frame, state=state, action=action, previous=previous, xi=context)
    torch.testing.assert_close(
        task.heads.reward(real),
        task.heads.reward_call.invoke(real.context, sim_states=real.sim_states).float() * task.heads.dt,
    )
    # Observation action input is the previously applied action by contract.
    observed = task.contexts.context(frame, state=state, action=previous, previous=previous, xi=context)
    policy_out = torch.empty(4, 2)
    policy_out.copy_(task.heads.policy_call.invoke(observed.context, sim_states=observed.sim_states))
    torch.testing.assert_close(task.heads.observation(observed), policy_out)
    zero = torch.zeros_like(action)
    critic_ctx = task.contexts.context(frame, state=state, action=zero, previous=zero, xi=context)
    value_out = torch.empty(4, 1)
    value_out.copy_(task.heads.value_call.invoke(real.context, sim_states=real.sim_states))
    torch.testing.assert_close(task.heads.critic_observation(critic_ctx), value_out)
    torch.testing.assert_close(
        task.heads.soft_termination(real), task.heads.soft_call.invoke(real.context, sim_states=real.sim_states)
    )


def test_heads_share_supplied_context_and_reward_soft_gradients() -> None:
    task = make_task()
    state = torch.randn(4, 4, requires_grad=True)
    action = torch.randn(4, task.heads.action_dim, requires_grad=True)
    previous = torch.randn_like(action)
    xi, frame = torch.randn_like(action), torch.arange(4)
    ctx = make_task().contexts.context(frame, state=state, action=action, previous=previous, xi=xi)
    torch.testing.assert_close(task.heads.observation(ctx), torch.cat((state[:, :1], action), -1))
    torch.testing.assert_close(task.heads.critic_observation(ctx), state[:, :1] + xi)
    torch.testing.assert_close(task.heads.goal(ctx)[:, 0], frame.float())
    rewards, probability = task.heads.reward(ctx), task.heads.soft_termination(ctx)
    torch.testing.assert_close(rewards, (state.square().sum(-1) - (action - previous).square().sum(-1)) * 0.06)
    gs, ga = torch.autograd.grad((rewards * (1 - probability)).sum(), (state, action))
    expected_state = state * (0.12 * (1 - probability))[:, None]
    expected_state[:, 0] -= rewards * probability * (1 - probability)
    torch.testing.assert_close(gs, expected_state)
    torch.testing.assert_close(ga, -0.12 * (action - previous) * (1 - probability)[:, None])


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_postprocessed_borrowed_observation_preserves_inputs_and_gradients(compiled: bool, dtype: torch.dtype) -> None:
    def borrowed(ctx: ManagerContext, state: torch.Tensor) -> torch.Tensor:
        return state[:, :1]

    cfg = replace(FixtureTaskCfg(), world_model_state={"state": _FixtureStateCfg(term=state_term(SimStateTerm(4)))})
    cfg.observations["policy"].terms["task"] = _ObsCfg(size=1, fn=borrowed, clip=(-1.0, 1.0), scale=2.0)
    task = ImaginedTask(cfg.for_imagined(), "cpu")
    observe = task.heads.observation
    if compiled:
        observe = torch.compile(observe, backend="aot_eager", fullgraph=True)
    state = torch.tensor([[-2.0, 3.0, 4.0, 5.0], [0.5, 3.0, 4.0, 5.0]], dtype=dtype, requires_grad=True)
    before = state.detach().clone()
    action = torch.zeros(2, 1, dtype=dtype)
    ctx = task.contexts.context(
        torch.arange(2), state=state, action=action, previous=action, xi=torch.zeros(2, 1, dtype=dtype)
    )
    out = observe(ctx)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.tensor([[-2.0], [1.0]]))
    torch.testing.assert_close(state, before)
    expected = torch.zeros_like(state)
    expected[1, 0] = 2.0
    torch.testing.assert_close(torch.autograd.grad(out.sum(), state)[0], expected)


def test_reward_output_is_float32_with_gradients_from_float64_term() -> None:
    task = make_task()
    state = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    action = torch.zeros(2, task.heads.action_dim, dtype=torch.float64)
    result = task.heads.reward(
        task.contexts.context(
            torch.arange(2),
            state=state,
            action=action,
            previous=action,
            xi=state.new_zeros((2, task.world_context.size)),
        )
    )
    assert result.dtype == torch.float32
    torch.testing.assert_close(torch.autograd.grad(result.sum(), state)[0], state * 0.12)


@pytest.mark.parametrize("n", [1, 15, 37])
def test_arbitrary_predicted_batch_has_reward_and_observation_gradients(n: int) -> None:
    task = make_task()
    state, action = torch.randn(n, 4, requires_grad=True), torch.randn(n, 1, requires_grad=True)
    frame, previous, context = torch.arange(n), torch.zeros(n, 1), torch.ones(n, 1)
    result = task.heads.reward(
        task.contexts.context(
            frame,
            state=state,
            action=action,
            previous=previous,
            xi=state.new_zeros((*frame.shape, task.world_context.size)),
        )
    )
    gs, ga = torch.autograd.grad(result.sum(), (state, action))
    torch.testing.assert_close(gs, state * 0.12)
    torch.testing.assert_close(ga, -action * 0.12)
    observation = task.heads.observation(
        task.contexts.context(frame, state=state, action=previous, previous=previous, xi=context)
    )
    assert observation.shape == (n, 2)
    expected = torch.zeros_like(state)
    expected[:, 0] = 1
    torch.testing.assert_close(torch.autograd.grad(observation.sum(), state)[0], expected)
    assert task.heads.goal(task.contexts.reference_context(frame)).shape == (n, 3)


@pytest.mark.parametrize("shape", [(), (4,), (3, 5), (2, 3, 4)])
def test_binder_flattens_horizon_batches_and_caller_restores_outputs(shape: tuple[int, ...]) -> None:
    task = make_task()
    state = torch.randn(*shape, 4, requires_grad=True)
    action = torch.randn(*shape, task.heads.action_dim, requires_grad=True)
    previous, context = torch.zeros_like(action), torch.randn(*shape, 1)
    frame = torch.zeros(shape, dtype=torch.long)
    shared = task.contexts.context(frame, state=state, action=action, previous=previous, xi=context)
    observed = task.contexts.context(frame, state=state, action=previous, previous=previous, xi=context)
    flat_rewards, flat_probability = task.heads.reward(shared), task.heads.soft_termination(shared)
    flat_observation, flat_critic = task.heads.observation(observed), task.heads.critic_observation(shared)
    flat_goals = task.heads.goal(task.contexts.reference_context(frame))
    assert flat_rewards.shape == flat_probability.shape == (frame.numel(),)
    assert flat_observation.shape == (frame.numel(), task.heads.observation_dim)
    assert flat_critic.shape == (frame.numel(), task.heads.critic_observation_dim)
    assert flat_goals.shape == (frame.numel(), 3)
    rewards, probability = flat_rewards.reshape(shape), flat_probability.reshape(shape)
    observation = flat_observation.reshape(*shape, task.heads.observation_dim)
    critic = flat_critic.reshape(*shape, task.heads.critic_observation_dim)
    goals = flat_goals.reshape(*shape, 3)
    torch.testing.assert_close(rewards, (state.square().sum(-1) - action.square().sum(-1)) * 0.06)
    torch.testing.assert_close(critic, state[..., :1] + context)
    torch.testing.assert_close(probability, state[..., 0].sigmoid())
    soft_gradient = torch.autograd.grad(probability.sum(), state, retain_graph=True)[0]
    expected_soft_gradient = torch.zeros_like(state)
    expected_soft_gradient[..., 0] = probability * (1 - probability)
    torch.testing.assert_close(soft_gradient, expected_soft_gradient)
    torch.testing.assert_close(goals[..., 0], frame.float())
    gs, ga = torch.autograd.grad(rewards.sum(), (state, action))
    torch.testing.assert_close(gs, 0.12 * state)
    torch.testing.assert_close(ga, -0.12 * action)
    expected = torch.zeros_like(state)
    expected[..., 0] = 1
    torch.testing.assert_close(torch.autograd.grad(observation.sum(), state)[0], expected)


def test_explicit_input_binding_drives_same_numerical_dispatch_values() -> None:
    class ShiftedState(SimStateTerm):
        def views(self, state: torch.Tensor) -> Mapping[SimDataQuery, torch.Tensor]:
            return {STATE_QUERY: state + 2}

    task = make_task(world_state=WorldStateManager({"state": state_term(ShiftedState(4))}))
    state, frame = torch.zeros(2, 4), torch.arange(2)
    action = torch.zeros(2, 1)
    context = task.contexts.context(frame, state=state, action=action, previous=action, xi=torch.zeros(2, 1))
    expected = (
        task.heads.reward_call.invoke(context.context, sim_states=context.sim_states).to(torch.float32) * task.heads.dt
    )
    torch.testing.assert_close(task.heads.reward(context), expected)
    torch.testing.assert_close(expected, torch.full((2,), 4 * 4 * 0.06))


def test_resolved_heads_rebind_physical_inputs_without_capturing_probe_tensors() -> None:
    task = make_task()
    action = torch.zeros(3, 1)
    execution = task.contexts.context(
        torch.arange(3), state=torch.zeros(3, 4), action=action, previous=action, xi=torch.zeros(3, 1)
    )
    for offset in (1.0, 2.0):
        state = torch.full((3, 4), offset, requires_grad=True)
        rebound = replace(execution, sim_states={task.contexts.query_keys[STATE_QUERY]: state})
        result = task.heads.reward(rebound)
        torch.testing.assert_close(result, torch.full((3,), 4 * offset**2 * 0.06))
        torch.testing.assert_close(torch.autograd.grad(result.sum(), state)[0], state * 0.12)
        torch.testing.assert_close(task.heads.observation(rebound)[:, :1], state[:, :1])


def test_contexts_use_configured_reference_command_name() -> None:
    cfg = replace(
        FixtureTaskCfg(),
        reference_command="timeline",
        world_model_state={"state": _FixtureStateCfg(term=state_term(SimStateTerm(4)))},
    )

    def timeline_value(ctx: ManagerContext, state: torch.Tensor) -> torch.Tensor:
        return state[:, :1] + ctx.commands["timeline"].context

    def timeline_goal(ctx: ManagerContext) -> torch.Tensor:
        return ctx.commands["timeline"].frame[:, None].expand(-1, 3)

    cfg.observations["value"].terms["task"] = _ObsCfg(size=1, fn=timeline_value)
    cfg.observations["goal"].terms["task"] = _ObsCfg(size=3, fn=timeline_goal, physical=False)
    task = ImaginedTask(cfg.for_imagined(), "cpu")
    frame = torch.tensor([1, 2])
    state = torch.randn(2, task.world_state.size, requires_grad=True)
    action = torch.zeros(2, task.heads.action_dim)
    xi = torch.randn(2, task.world_context.size, requires_grad=True)

    physical = task.contexts.context(frame, state=state, action=action, previous=action, xi=xi)
    reference_only = task.contexts.reference_context(frame)
    for ctx in (physical, reference_only):
        assert tuple(ctx.context.commands) == ("timeline",)
        torch.testing.assert_close(ctx.context.commands["timeline"].frame, frame)
        torch.testing.assert_close(ctx.context.commands["timeline"].command, torch.ones(2, 3))
    torch.testing.assert_close(physical.context.commands["timeline"].context, xi)
    torch.testing.assert_close(physical.sim_states[task.contexts.query_keys[STATE_QUERY]], state)


@pytest.mark.parametrize("shape", [(), (4,), (3, 5)])
def test_goal_uses_flat_frames_without_constructing_physical_inputs(shape: tuple[int, ...]) -> None:
    task = make_task()
    frame = torch.full(shape, 2, dtype=torch.long)
    ctx = task.contexts.reference_context(frame)
    assert len(ctx.sim_states) == len(ctx.context.actions) == len(ctx.context.metrics) == 0
    assert ctx.context.env_id.shape == ctx.context.terminated.shape == (frame.numel(),)
    assert ctx.context.sim_reset_requested.shape == (frame.numel(), 1)
    flat = task.heads.goal(ctx)
    assert flat.shape == (frame.numel(), task.heads.observation_spec["goal"].space.shape[0])
    goals = flat.reshape(*shape, task.heads.observation_spec["goal"].space.shape[0])
    assert goals.shape == (*shape, task.heads.observation_spec["goal"].space.shape[0])
    torch.testing.assert_close(goals[..., 0], frame.float())


def test_missing_predicted_input_reports_its_declared_query() -> None:
    with pytest.raises(ValueError, match=r"DofPositionQuery\(\).*no declared input binding"):
        make_task(world_state=WorldStateManager({"state": state_term(EuclideanState(4))}))


def test_imagined_evaluation_does_not_mutate_the_supplied_context() -> None:
    state, frame = torch.randn(3, 4), torch.arange(3)
    action, context = torch.zeros(3, 1), torch.ones(3, 1)
    task = make_task()
    ctx = task.contexts.context(frame, state=state, action=action, previous=action, xi=context)
    reference = ctx.context.commands["reference"]
    watched = (
        reference.frame,
        reference.context,
        reference.command,
        state,
        ctx.context.actions["action"].raw_history.action_queue,
        ctx.context.sim_reset_requested,
    )
    before = [tensor.clone() for tensor in watched]
    # Repeated numerical evaluation must never mutate the supplied context:
    # the reference view carries no lifecycle hooks by construction.
    for _ in range(3):
        task.heads.reward(ctx)
        task.heads.observation(ctx)
        task.heads.critic_observation(ctx)
        task.heads.soft_termination(ctx)
        task.heads.goal(ctx)
    for old, actual in zip(before, watched, strict=True):
        torch.testing.assert_close(old, actual)
