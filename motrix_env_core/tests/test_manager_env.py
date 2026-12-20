# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""ManagerEnv lifecycle and term-registry contracts on the Torch executor.

The fixtures build a physics-less manager env (``physics_step`` is a no-op):
action and command terms encode all observable state, so reset semantics,
observation lifetimes, perf phases, and term validation can be asserted
without a simulator backend.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from dataclasses import field as dataclass_field

import gymnasium as gym
import numpy as np
import pytest
import torch
from test_manager_numerical import _context

from motrix_env_core.base import EnvCfg  # noqa: E402
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg  # noqa: E402
from motrix_env_core.manager import (  # noqa: E402
    ActionCfg,
    ActionTerm,
    CommandCfg,
    CommandTerm,
    ManagerActionsCfg,
    ManagerBasedEnvCfg,
    ManagerCommandsCfg,
    ManagerContext,
    ManagerEnv,
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ManagerRewardsCfg,
    ManagerTerminationsCfg,
    ObservationTermCfg,
    ObsTerm,
    RewardTerm,
    RewardTermCfg,
    TerminationTerm,
    TerminationTermCfg,
    metric,
)
from motrix_env_core.manager.actions import build_action
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.metrics import FuncMetricCfg
from motrix_env_core.manager.observations import assemble_observation_terms, create_observation_groups
from motrix_env_core.manager.resolver import ObservationTermCall, resolve_observation_calls
from motrix_env_core.manager.shared import SharedDataCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg, time_out
from motrix_env_core.mdp.observations import add_uniform_noise
from motrix_env_core.sim.selection.actuator import ActuatorSelector  # noqa: E402


@dataclass(frozen=True)
class _TestActionTerm(ActionTerm):
    source: torch.Tensor
    reset_flags: torch.Tensor

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        self.source.copy_(actions)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.reset_flags.zero_()
        self.reset_flags[env_ids] = True


@dataclass(frozen=True, slots=True)
class _ObservationParams:
    offset: torch.Tensor
    scale: float
    source: torch.Tensor


def _injected_observation(ctx: ManagerContext, params: _ObservationParams) -> torch.Tensor:
    return torch.cat((params.source * params.scale + params.offset[0], ctx.commands["counter"].command), dim=1)


@configclass(kw_only=True)
class _InjectedObservationCfg(ObservationTermCfg):
    action_gain: float

    def __call__(self, env: ManagerEnv) -> ObsTerm:
        source = env.actions["test"].source
        return ObsTerm(
            _injected_observation,
            _ObservationParams(torch.from_numpy(np.asarray([1.0], dtype=np.float32)), float(self.action_gain), source),
        )


def _derived_observation(ctx: ManagerContext) -> torch.Tensor:
    return ctx.commands["counter"].double


@configclass(kw_only=True)
class _DerivedObservationCfg(ObservationTermCfg):
    def __call__(self, env: ManagerEnv) -> ObsTerm:
        del env
        return ObsTerm(_derived_observation)


def _lane_observation(ctx: ManagerContext) -> torch.Tensor:
    return ctx.env_id[:, None].to(torch.float32)


@configclass(kw_only=True)
class _LaneObservationCfg(ObservationTermCfg):
    def __call__(self, env: ManagerEnv) -> ObsTerm:
        del env
        return ObsTerm(_lane_observation)


@configclass
class _LanePolicyObsCfg(ManagerObservationGroupCfg):
    terms: dict[str, ObservationTermCfg | None] = {"lane": _LaneObservationCfg()}


@configclass
class _LaneObservationsCfg(ManagerObservationsCfg):
    policy: _LanePolicyObsCfg = _LanePolicyObsCfg()


def _injected_reward(ctx: ManagerContext, source: torch.Tensor):
    return source[:, 0]


@configclass(kw_only=True)
class _InjectedRewardCfg(RewardTermCfg):
    def __call__(self, env: ManagerEnv) -> RewardTerm:
        return RewardTerm(_injected_reward, env.actions["test"].source)


def _injected_termination(ctx: ManagerContext, threshold, source: torch.Tensor) -> bool:
    value = source[:, 0]
    ctx.metrics["source_at_termination"][:, 0] = value
    return value >= threshold


@configclass(kw_only=True)
class _InjectedTerminationCfg(TerminationTermCfg):
    threshold: float

    def __call__(self, env: ManagerEnv) -> TerminationTerm:
        return TerminationTerm(
            _injected_termination,
            float(self.threshold),
            env.actions["test"].source,
            metric_names=("source_at_termination",),
        )


@configclass(kw_only=True)
class _TestActionCfg(ActionCfg):
    actuators: ActuatorSelector | None = None

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        return _TestActionTerm(torch.zeros(ctx.num_envs, 1), torch.zeros(ctx.num_envs, 1, dtype=torch.bool))


@configclass(kw_only=True)
class _SecondActionCfg(ActionCfg):
    actuators: ActuatorSelector | None = None

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        high = np.asarray([2.0, 3.0], dtype=np.float32)
        return gym.spaces.Box(-high, high)

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        return _TestActionTerm(torch.zeros(ctx.num_envs, 2), torch.zeros(ctx.num_envs, 1, dtype=torch.bool))


@configclass(kw_only=True)
class _CounterCommandCfg(CommandCfg):
    def __call__(self, ctx: BuildContext) -> CommandTerm:
        shape = (ctx.num_envs, 1)
        return _CounterCommand(
            command=torch.zeros(shape, dtype=torch.float32),
            double=torch.zeros(shape, dtype=torch.float32),
            reward_sum=torch.zeros(shape, dtype=torch.float32),
        )


@dataclass(frozen=True, slots=True)
class _CounterGauges:
    """Nested kernel-data sub-object carrying its own metric gauge."""

    step_sum: torch.Tensor = metric(name="counter_step_sum", scalar=True)


@dataclass(frozen=True, slots=True)
class _CounterCommand(CommandTerm):
    double: torch.Tensor = metric()
    reward_sum: torch.Tensor = metric(name="reward_sum")
    gauges: _CounterGauges = dataclass_field(default_factory=_CounterGauges)

    def update(self: "_CounterCommand", ctx: ManagerContext) -> None:
        self.double[:, 0] = 2.0 * ctx.actions["test"].source[:, 0]

    def advance(self: "_CounterCommand", ctx: ManagerContext) -> None:
        self.command[:, 0] += ctx.dt
        self.reward_sum[:, 0] += ctx.reward
        self.gauges.step_sum.fill_(1.0)

    def reset(self: "_CounterCommand", ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        self.command[env_ids, 0] = -1.0


@configclass
class _ManagerPolicyObsCfg(ManagerObservationGroupCfg):
    terms: dict[str, ObservationTermCfg | None] = {
        "injected": _InjectedObservationCfg(action_gain=3.0),
        "derived": _DerivedObservationCfg(),
        "lane": _LaneObservationCfg(),
    }


@configclass
class _ManagerObservationsCfg(ManagerObservationsCfg):
    policy: _ManagerPolicyObsCfg = _ManagerPolicyObsCfg()


@configclass
class _ManagerRewardsCfg(ManagerRewardsCfg):
    source: _InjectedRewardCfg = _InjectedRewardCfg(weight=2.0)


@configclass
class _ManagerTerminationsCfg(ManagerTerminationsCfg):
    timeout: FuncTerminationCfg = FuncTerminationCfg(func=time_out, time_out=True)
    limit: _InjectedTerminationCfg = _InjectedTerminationCfg(threshold=0.5)


def _manager_groups(*, scale: float = 3.0, threshold: float = 0.5, reward_weight: float = 2.0) -> ManagerBasedEnvCfg:
    return ManagerBasedEnvCfg(
        observations=_ManagerObservationsCfg(
            policy=_ManagerPolicyObsCfg(
                terms={
                    "injected": _InjectedObservationCfg(action_gain=scale),
                    "derived": _DerivedObservationCfg(),
                    "lane": _LaneObservationCfg(),
                }
            ),
        ),
        rewards=_ManagerRewardsCfg(source=_InjectedRewardCfg(weight=reward_weight)),
        terminations=_ManagerTerminationsCfg(limit=_InjectedTerminationCfg(threshold=threshold)),
    )


@configclass
class _ManagerCommandsCfg(ManagerCommandsCfg):
    counter: _CounterCommandCfg = _CounterCommandCfg()


@configclass
class _ManagerActionsCfg(ManagerActionsCfg):
    test: _TestActionCfg = _TestActionCfg()


@configclass
class _ManagerEnvCfg(ManagerBasedEnvCfg):
    scene: SceneCfg = SceneCfg()
    commands: _ManagerCommandsCfg = _ManagerCommandsCfg()
    actions: _ManagerActionsCfg = _ManagerActionsCfg()
    observations: _ManagerObservationsCfg = _manager_groups().observations
    rewards: _ManagerRewardsCfg = _manager_groups().rewards
    terminations: _ManagerTerminationsCfg = _manager_groups().terminations


class _ManagerEnv(ManagerEnv[EnvCfg]):
    def __init__(
        self,
        num_envs: int = 2,
        rand_seed: int = 1,
        max_episode_seconds: float | None = None,
    ):
        cfg = _ManagerEnvCfg(max_episode_seconds=max_episode_seconds)
        super().__init__(cfg, num_envs, seed=rand_seed)

    def physics_step(self) -> None:
        pass


def _counter_command(env: _ManagerEnv) -> _CounterCommand:
    command = env.command_terms["counter"]
    assert isinstance(command, _CounterCommand)
    return command


def _policy_window(values: torch.Tensor, history_length: int) -> torch.Tensor:
    """Read declared widths (2, 1, 1) as term-major chronological windows."""
    return torch.cat(
        [
            part.reshape(values.shape[0], history_length, width)
            for part, width in zip(
                values.split([2 * history_length, history_length, history_length], dim=-1), (2, 1, 1)
            )
        ],
        dim=-1,
    )


@pytest.mark.parametrize("policy_h,value_h", [(1, 1), (3, 1), (2, 3)])
def test_history_terms_oldest_to_newest_and_partial_episode_reset(policy_h: int, value_h: int) -> None:
    cfg = _ManagerEnvCfg(
        observations={
            "policy": _ManagerPolicyObsCfg(history_length=policy_h),
            "value": _LanePolicyObsCfg(history_length=value_h),
        }
    )
    env = ManagerEnv(cfg, num_envs=2)
    env.physics_step = lambda: None
    env.initialize()
    state = env.state
    assert env.observation_spec.policy.space.shape == (4 * policy_h,)
    assert env.observation_spec.value.space.shape == (value_h,)
    assert env.observation_spec.policy.frame_space.shape == (4 * policy_h,)
    assert env.observation_spec.policy.history_length == 1
    frames = [_policy_window(env.state.obs.policy, policy_h)[:, -1].clone()]
    torch.testing.assert_close(_policy_window(state.obs.policy, policy_h), frames[0][:, None].expand(-1, policy_h, -1))
    for action in (0.1, 0.2, 0.3):
        state = env.step(torch.full((2, 1), action))
        frames.append(_policy_window(env.state.obs.policy, policy_h)[:, -1].clone())
        expected = ([frames[0]] * policy_h + frames[1:])[-policy_h:]
        torch.testing.assert_close(_policy_window(state.obs.policy, policy_h), torch.stack(expected, dim=1))
    untouched = state.obs.policy[1].clone()
    frame_untouched = _policy_window(env.state.obs.policy, policy_h)[:, -1][1].clone()
    env.reset(torch.tensor([0]))
    env.reset_observation(env.state, env_ids=torch.tensor([0]))
    current = _policy_window(env.state.obs.policy, policy_h)[:, -1]
    torch.testing.assert_close(_policy_window(env.state.obs.policy, policy_h)[0], current[0].expand(policy_h, -1))
    torch.testing.assert_close(env.state.obs.policy[1], untouched)
    torch.testing.assert_close(current[1], frame_untouched)


@pytest.mark.parametrize("history_length", [1, 3])
def test_explicit_sim_only_reset_waits_for_next_control_step(history_length: int) -> None:
    cfg = _ManagerEnvCfg(observations={"policy": _ManagerPolicyObsCfg(history_length=history_length)})
    env = ManagerEnv(cfg, num_envs=2)
    env.physics_step = lambda: None
    env.initialize()
    state = env.step(torch.full((2, 1), 0.1))
    published = state.obs.policy.clone()
    steps = state.episode_steps.clone()
    env.reset(torch.empty(0, dtype=torch.long), sim_reset_ids=torch.tensor([1]))
    assert env.command_terms["counter"].command[1, 0] == -1.0
    torch.testing.assert_close(env.state.obs.policy, published)
    torch.testing.assert_close(env.state.episode_steps, steps)
    state = env.step(torch.full((2, 1), 0.2))
    window = _policy_window(state.obs.policy, history_length)
    torch.testing.assert_close(window[:, :-1], _policy_window(published, history_length)[:, 1:])
    torch.testing.assert_close(state.episode_steps, steps + 1)
    assert window[1, -1, 1] == pytest.approx(-1.0 + env.cfg.ctrl_dt)
    assert window[1, -1, 0] == pytest.approx(1.6)
    # Explicit whole-batch publication is an additional frame, not a cache read.
    snapshot = window.clone()
    env.compute_observation(state)
    updated = _policy_window(state.obs.policy, history_length)
    torch.testing.assert_close(updated[:, :-1], snapshot[:, 1:])
    torch.testing.assert_close(updated[:, -1], snapshot[:, -1])


def test_history_final_preview_owned_frames_and_sim_only_reset() -> None:
    cfg = _ManagerEnvCfg(
        max_episode_seconds=0.03,
        observations={"policy": _ManagerPolicyObsCfg(history_length=3)},
    )
    env = ManagerEnv(cfg, num_envs=2)
    env.physics_step = lambda: None
    env.initialize()
    state = env.state
    state = env.step(torch.full((2, 1), 0.1))
    prefix = _policy_window(state.obs.policy, 3).clone()
    # Request a simulator-only reset during the real control step. It changes
    # the endpoint command but must retain this episode's historical prefix.
    evaluate = env._manager_kernels.evaluate_kernel

    def request_sim_reset(weights, buffers, outputs):
        evaluate(weights, buffers, outputs)
        env._sim_reset_requested[1] = True

    env._manager_kernels = replace(env._manager_kernels, evaluate_kernel=request_sim_reset)
    state.episode_steps[0] = 2
    state = env.step(torch.full((2, 1), 0.2))
    final = state.final_obs
    assert final is not None
    final_frame = _policy_window(final.obs.policy, 3)[:, -1]
    torch.testing.assert_close(final.env_ids, torch.tensor([0]))
    expected = torch.cat((prefix[[0], 1:], final_frame[:, None]), dim=1)
    torch.testing.assert_close(_policy_window(final.obs.policy, 3), expected)
    frame = _policy_window(env.state.obs.policy, 3)[:, -1]
    assert state.episode_steps[1] == 2
    assert frame[1, 1] == -1.0
    torch.testing.assert_close(_policy_window(state.obs.policy, 3)[0], frame[0].expand(3, -1))
    torch.testing.assert_close(_policy_window(state.obs.policy, 3)[1][:-1], prefix[1, 1:])
    saved = final_frame.clone()
    state.episode_steps.zero_()
    env.step(torch.full((2, 1), 0.1))
    assert env.state.final_obs is None
    torch.testing.assert_close(final_frame, saved)
    env.reset(torch.tensor([1]))
    assert env.state.final_obs is None


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("history_length", [1, 3])
def test_named_goal_group_history_reset_and_final_observations(history_length: int, capture: bool) -> None:
    @configclass
    class _NamedObservationsCfg(ManagerObservationsCfg):
        policy: _LanePolicyObsCfg = _LanePolicyObsCfg()
        goal: _ManagerPolicyObsCfg = _ManagerPolicyObsCfg(history_length=history_length)

    cfg = _ManagerEnvCfg(max_episode_seconds=0.03, observations=_NamedObservationsCfg())
    env = ManagerEnv(cfg, num_envs=2)
    env.physics_step = lambda: None
    env.initialize()
    initial = env.state
    assert set(initial.obs.groups) == {"policy", "goal"}
    assert env.observation_spec["goal"].space.shape == (4 * history_length,)
    assert initial.obs.value is None
    torch.testing.assert_close(
        _policy_window(initial.obs["goal"], history_length),
        _policy_window(initial.obs["goal"], history_length)[:, -1][:, None].expand(-1, history_length, -1),
    )
    state = env.step(torch.full((2, 1), 0.1))
    prefix = _policy_window(state.obs["goal"], history_length).clone()
    state.episode_steps[0] = 2
    state = env.step(torch.full((2, 1), 0.2), capture_final_obs=capture)
    final = state.final_obs
    assert state.truncated.tolist() == [True, False]
    assert (final is not None) is capture
    if final is not None:
        torch.testing.assert_close(final.env_ids, torch.tensor([0]))
        expected_endpoint = torch.tensor([[1.6, -1.0 + 2 * cfg.ctrl_dt, 0.4, 0.0]])
        expected_final = torch.cat((prefix[[0], 1:], expected_endpoint[:, None]), dim=1)
        torch.testing.assert_close(_policy_window(final.obs["goal"], history_length), expected_final)
    goal = _policy_window(state.obs["goal"], history_length)
    torch.testing.assert_close(goal[0], goal[0, -1:].expand(history_length, -1))
    torch.testing.assert_close(goal[1, :-1], prefix[1, 1:])
    saved_final = final.obs["goal"].clone() if final is not None else None
    untouched = state.obs["goal"][1].clone()
    env.reset(torch.tensor([0]))
    env.reset_observation(env.state, torch.tensor([0]))
    torch.testing.assert_close(env.state.obs["goal"][1], untouched)
    env.step(torch.full((2, 1), 0.1))
    if final is not None:
        torch.testing.assert_close(final.obs["goal"], saved_final)


def test_action_and_command_terms_are_environment_owned() -> None:
    env = _ManagerEnv(num_envs=3)

    assert isinstance(env.action_terms["test"], ActionTerm)
    assert env.action_terms["test"] is env._action_manager.terms["test"]
    assert env.action_terms["test"].raw_history.action_queue.shape[0] == 3
    assert _counter_command(env) is env.command_terms["counter"]
    build = env._build_context()
    assert build.num_envs == 3 and build.seed == 1
    assert build.commands["counter"] is env.command_terms["counter"]
    assert build.actions["test"] is env.action_terms["test"]


def test_same_cfg_class_instances_keep_independent_runtime_state() -> None:
    """Cfg-produced state must be freshly allocated per environment instance.

    The framework consumes cfg values by reference (no defensive clone), so
    two environments built from the same cfg class must not share any mutable
    per-env buffer: their action queues and command state stay distinct
    objects and interleaved stepping only reflects each environment's own
    actions and resets.
    """
    first = _ManagerEnv(num_envs=3)
    second = _ManagerEnv(num_envs=3)
    first.initialize()
    second.initialize()

    first_queue = first.action_terms["test"].raw_history.action_queue
    second_queue = second.action_terms["test"].raw_history.action_queue
    assert first_queue.data_ptr() != second_queue.data_ptr()
    assert _counter_command(first).command.data_ptr() != _counter_command(second).command.data_ptr()
    assert _counter_command(first).double.data_ptr() != _counter_command(second).double.data_ptr()

    dt = float(first.cfg.ctrl_dt)
    first_state = first.step(torch.full((3, 1), 0.1, dtype=torch.float32))
    second_state = second.step(torch.full((3, 1), -0.1, dtype=torch.float32))
    first.step(torch.full((3, 1), 0.2, dtype=torch.float32))
    second.step(torch.full((3, 1), -0.2, dtype=torch.float32))
    del first_state, second_state
    first.reset(torch.tensor([0], dtype=torch.long))
    second.reset(torch.tensor([0], dtype=torch.long))

    np.testing.assert_allclose(_counter_command(first).double.numpy()[:, 0], [0.4, 0.4, 0.4])
    np.testing.assert_allclose(_counter_command(second).double.numpy()[:, 0], [-0.4, -0.4, -0.4])
    np.testing.assert_allclose(_counter_command(first).command.numpy()[:, 0], [-1.0, -1.0 + 2 * dt, -1.0 + 2 * dt])
    np.testing.assert_allclose(_counter_command(second).command.numpy()[:, 0], [-1.0, -1.0 + 2 * dt, -1.0 + 2 * dt])


def test_reset_rejects_numpy_ids_and_non_integer_dtype() -> None:
    """The manager frontend's public reset currency is uniformly torch."""
    env = _ManagerEnv(num_envs=3)
    env.initialize()

    with pytest.raises(TypeError, match="torch.tensor"):
        env.reset(np.asarray([0]))
    with pytest.raises(TypeError, match="torch.tensor"):
        env.reset(torch.tensor([0]), sim_reset_ids=np.asarray([1]))
    with pytest.raises(TypeError, match="integer dtype"):
        env.reset(torch.tensor([0.0]))


def test_command_rematerialization_reuses_transition_kernel_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _ManagerEnv(num_envs=3)
    env.initialize()
    state = env.state
    read_count = 0
    refresh_sim_reads = env._refresh_sim_reads

    def record_read() -> None:
        nonlocal read_count
        read_count += 1
        refresh_sim_reads()

    monkeypatch.setattr(env, "_refresh_sim_reads", record_read)

    env.compute_transition(state)

    assert read_count == 1


def test_episode_reset_reuses_transition_kernel_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _ManagerEnv(num_envs=3)
    env.initialize()
    read_count = 0
    refresh_sim_reads = env._refresh_sim_reads

    def record_read() -> None:
        nonlocal read_count
        read_count += 1
        refresh_sim_reads()

    monkeypatch.setattr(env, "_refresh_sim_reads", record_read)

    state = env.step(torch.ones((env.num_envs, 1), dtype=torch.float32))

    np.testing.assert_array_equal(state.terminated, True)
    assert read_count == 1


def test_manager_cfg_accepts_dict_groups_and_empty_commands() -> None:
    cfg = ManagerBasedEnvCfg(
        scene=SceneCfg(),
        actions={"test": _TestActionCfg()},
        commands={},
        observations={"policy": {"lane": _LaneObservationCfg()}},
    )
    env = ManagerEnv(cfg, num_envs=2)

    env.initialize()

    state = env.state

    assert cfg.command_cfgs() == {}
    assert env.command_terms == {}
    assert tuple(cfg.action_cfgs()) == ("test",)
    assert tuple(env.observation_groups["policy"].terms)[0].name == "lane"
    np.testing.assert_array_equal(state.obs.policy[:, 0], [0.0, 1.0])


def test_action_factories_create_independent_terms() -> None:
    cfg = _TestActionCfg()
    ctx = BuildContext(cfg=ManagerBasedEnvCfg(), actions={}, commands={}, num_envs=2, seed=17)
    space = cfg.action_space(model={})
    first = build_action(cfg, ctx, model={}, name="first", space=space)
    second = build_action(cfg, ctx, model={}, name="second", space=space)
    assert first is not second
    first.process(_context(ctx.num_envs), torch.ones(2, 1))
    torch.testing.assert_close(second.source, torch.zeros(2, 1))
    assert first.raw_history.action_queue.data_ptr() != second.raw_history.action_queue.data_ptr()


def test_multiple_action_terms_concatenate_spaces_and_receive_ordered_slices() -> None:
    def _multiple_action_observation(ctx: ManagerContext) -> torch.Tensor:
        return torch.cat((ctx.actions["test"].current(), ctx.actions["second"].current()), dim=1)

    @configclass(kw_only=True)
    class _MultipleActionObservationCfg(ObservationTermCfg):
        def __call__(self, env: ManagerEnv) -> ObsTerm:
            del env
            return ObsTerm(_multiple_action_observation)

    @configclass
    class _MultipleActionPolicyCfg(ManagerObservationGroupCfg):
        terms: dict[str, ObservationTermCfg | None] = {"actions": _MultipleActionObservationCfg()}

    @configclass
    class _MultipleActionObservationsCfg(ManagerObservationsCfg):
        policy: _MultipleActionPolicyCfg = _MultipleActionPolicyCfg()

    @configclass
    class _MultipleActionsCfg(ManagerActionsCfg):
        test: _TestActionCfg = _TestActionCfg()
        second: _SecondActionCfg = _SecondActionCfg()

    cfg = _ManagerEnvCfg(actions=_MultipleActionsCfg(), observations=_MultipleActionObservationsCfg())
    env = ManagerEnv(cfg, num_envs=2)
    env.initialize()
    state = env.state
    actions = torch.tensor([[0.25, 1.0, 2.0], [0.5, -1.0, -2.0]], dtype=torch.float32)

    env.apply_action(actions, state)

    assert tuple(env.action_terms) == ("test", "second")
    assert [(term.name, term.input_slice) for term in env.manager_layout.actions] == [
        ("test", slice(0, 1)),
        ("second", slice(1, 3)),
    ]
    assert env.action_space.shape == (3,)
    np.testing.assert_array_equal(env.action_space.low, [-1.0, -2.0, -3.0])
    np.testing.assert_array_equal(env.action_space.high, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(env.action_terms["test"].current(), actions[:, :1])
    np.testing.assert_array_equal(env.action_terms["second"].current(), actions[:, 1:])
    env._refresh_sim_reads()
    env._observation_manager.commit()
    np.testing.assert_array_equal(state.obs.policy, actions)
    assert [(term.name, term.input_slice) for term in env.manager_layout.actions] == [
        ("test", slice(0, 1)),
        ("second", slice(1, 3)),
    ]

    state.terminated[:] = torch.tensor([False, True])
    env._reset_done_envs()
    np.testing.assert_array_equal(env.action_terms["test"].reset_flags[:, 0], [False, True])
    np.testing.assert_array_equal(env.action_terms["second"].reset_flags[:, 0], [False, True])


def test_multiple_action_terms_validate_total_action_shape() -> None:
    env = _ManagerEnv(num_envs=2)
    env.initialize()
    state = env.state

    with pytest.raises(ValueError, match=r"Expected action shape \(2, 1\), got \(2, 2\)"):
        env.apply_action(torch.zeros((2, 2), dtype=torch.float32), state)


@pytest.mark.parametrize("seed", [None, 7])
def test_manager_construction_does_not_reseed_or_consume_default_rng(seed: int | None) -> None:
    torch.manual_seed(193)
    torch.rand(5)
    before = torch.get_rng_state().clone()
    created = ManagerEnv(_ManagerEnvCfg(), seed=seed)
    assert torch.equal(before, torch.get_rng_state())
    sample = created._random.uniform((16,))
    torch.set_rng_state(before)
    torch.testing.assert_close(sample, torch.rand(16), rtol=0, atol=0)


def test_managers_share_training_seeded_default_stream() -> None:
    torch.manual_seed(7)
    first, second = _ManagerEnv(rand_seed=7), _ManagerEnv(rand_seed=8)
    draws = [first._random.uniform((3, 2)), torch.rand(13), second._random.uniform((3, 2))]
    torch.manual_seed(7)
    for actual, shape in zip(draws, ((3, 2), (13,), (3, 2)), strict=True):
        torch.testing.assert_close(actual, torch.rand(shape), rtol=0, atol=0)


def test_transition_phase_hooks_fire_in_mdp_order() -> None:
    env = _ManagerEnv()
    env.physics_step = lambda: None
    order: list[str] = []
    env._pre_action = lambda actions, state: order.append("pre_action")
    env._post_action = lambda actions, state: order.append("post_action")
    env._post_physics = lambda state: order.append("post_physics")
    original_evaluate = env._execute_evaluate_kernel
    env._execute_evaluate_kernel = lambda: order.append("evaluate")

    env.initialize()
    order.clear()
    env.step(torch.zeros(env.num_envs, 1))

    # The three phase hooks bracket the MDP timeline: action application is
    # surrounded by pre/post action, and post physics fires after the sim
    # reads refresh but before the evaluate kernel runs.
    assert order == ["pre_action", "post_action", "post_physics", "evaluate"]
    original_evaluate()


@pytest.mark.parametrize("history_length", [1, 3])
@pytest.mark.parametrize("ending", ["termination", "truncation"])
def test_phase_hooks_read_published_starting_observation(history_length: int, ending: str) -> None:
    cfg = _ManagerEnvCfg(
        observations={"policy": _ManagerPolicyObsCfg(history_length=history_length)},
        max_episode_seconds=0.02 if ending == "truncation" else None,
    )
    env = ManagerEnv(cfg, num_envs=2)
    env.physics_step = lambda: None
    observed: list[torch.Tensor] = []
    env._pre_action = lambda actions, state: observed.append(state.obs.policy.clone())
    env._post_action = lambda actions, state: observed.append(state.obs.policy.clone())
    env._post_physics = lambda state: observed.append(state.obs.policy.clone())
    previous = env.initialize().obs.policy
    assert bool(previous.any())

    for index, value in enumerate((0.2, 0.9 if ending == "termination" else 0.3, 0.1)):
        snapshot = previous.clone()
        observed.clear()
        result = env.step(torch.full((2, 1), value))
        assert len(observed) == 3
        for hook_obs in observed:
            torch.testing.assert_close(hook_obs, snapshot)
        torch.testing.assert_close(previous, snapshot)
        if index == 1:
            assert bool(result.done.all())
        previous = result.obs.policy


def test_step_perf_records_standard_and_manager_phases() -> None:
    env = _ManagerEnv()
    env.initialize()
    state = env.state
    assert state.episode_steps.shape == (env.num_envs,)
    assert set(state.reward_terms) == {"source"}
    actions = torch.zeros((env.num_envs, 1), dtype=torch.float32)

    env.step(actions)
    assert env.perf.snapshot() == ()

    env.perf.enable()
    env.step(actions)

    step = env.perf.snapshot()[0]
    assert [child.name for child in step.children] == [
        "apply_action",
        "physics",
        "transition",
        "reset",
        "observation",
    ]
    assert [child.name for child in step.child("transition").children] == [
        "read_inputs",
        "evaluate",
    ]
    assert [child.name for child in step.child("transition").child("read_inputs").children] == ["sim_read"]
    assert [child.name for child in step.child("reset").children] == ["done_mask"]
    assert [child.name for child in step.child("observation").children] == ["observe"]


def test_step_preserves_previous_observation_with_alternating_preallocated_buffers() -> None:
    env = _ManagerEnv()
    env.initialize()
    initial = env.state
    initial_policy = initial.obs.policy
    initial_snapshot = initial_policy.clone()

    first = env.step(torch.full((env.num_envs, 1), 0.25, dtype=torch.float32))

    np.testing.assert_array_equal(initial_policy, initial_snapshot)
    assert initial_policy.data_ptr() != first.obs.policy.data_ptr()
    first_policy = first.obs.policy
    first_snapshot = first_policy.clone()

    second = env.step(torch.full((env.num_envs, 1), 0.5, dtype=torch.float32))

    np.testing.assert_array_equal(first_policy, first_snapshot)
    assert first_policy.data_ptr() != second.obs.policy.data_ptr()
    assert initial_policy.data_ptr() == second.obs.policy.data_ptr()


def test_manager_context_is_injected_once_and_reused_across_all_term_kinds() -> None:
    env = _ManagerEnv()
    env.initialize()
    state = env.state

    action = env.action_terms["test"]
    assert isinstance(action, ActionTerm)
    command = _counter_command(env)
    assert env._compiled_manager_program is not None
    context = env._compiled_manager_program.context
    assert context.actions["test"] is action
    assert context.commands["counter"] is command
    assert context.dt == float(env.cfg.ctrl_dt)
    assert [term.output_slice for term in env.manager_layout.observations["policy"].terms] == [
        slice(0, 2),
        slice(2, 3),
        slice(3, 4),
    ]

    env._action_manager.process_actions(env._manager_context, torch.tensor([0.25, 0.75])[:, None])
    env.compute_transition(state)
    # Exercise dispatch independently of the cached normal-publication lifecycle.
    env._manager_kernels.observe_kernel(state.obs)

    assert env.action_terms["test"] is action
    assert env.command_terms["counter"] is command
    np.testing.assert_allclose(state.obs.policy[:, 0], [1.75, 3.25])
    # advance added one ctrl_dt to the reset command value of -1.0.
    np.testing.assert_allclose(state.obs.policy[:, 1], -1.0 + env.cfg.ctrl_dt)
    np.testing.assert_allclose(state.obs.policy[:, 2], [0.5, 1.5])
    np.testing.assert_allclose(state.obs.policy[:, 3], [0.0, 1.0])
    np.testing.assert_allclose(state.reward, [0.005, 0.015])
    np.testing.assert_array_equal(state.terminated, [False, True])
    np.testing.assert_allclose(env._metrics_manager.metrics["source_at_termination"][:, 0], [0.25, 0.75])
    np.testing.assert_array_equal(state.metrics["limit"], [False, True])
    np.testing.assert_allclose(np.ravel(state.metrics["double"]), [0.5, 1.5])
    np.testing.assert_allclose(state.reward_terms["source"], [0.005, 0.015])
    assert env._compiled_manager_program is not None


def test_reset_keeps_command_metric_alias_for_direct_context() -> None:
    env = _ManagerEnv(num_envs=2)
    env.initialize()
    state = env.state
    command = _counter_command(env)
    command.command[:] = 3.0
    state.terminated[:] = torch.tensor([True, False])

    env._reset_done_envs()

    assert command.double.data_ptr() == env._metrics_manager.metrics["double"].data_ptr()
    np.testing.assert_allclose(command.command[:, 0], [-1.0, 3.0])
    np.testing.assert_allclose(state.metrics["double"], [0.0, 0.0])


def test_sim_data_refreshes_sim_views_in_place_without_rebuilding_context() -> None:
    env = _ManagerEnv(num_envs=3)
    env.initialize()
    assert env._compiled_manager_program is not None
    program = env._compiled_manager_program
    context = program.context
    sim_views = {key: value for key, value in program.sim_states.items()}

    env._sim_reads.execute()
    env._sim_reads.execute(torch.tensor([0, 2], dtype=torch.int64))

    assert program.context is context
    assert all(program.sim_states[key] is view for key, view in sim_views.items())


def test_command_evaluation_updates_state_only_in_evaluate_kernel() -> None:
    env = _ManagerEnv()
    env.initialize()
    state = env.state
    assert env._compiled_manager_program is not None
    action = env.action_terms["test"]
    assert isinstance(action, ActionTerm)
    env._action_manager.process_actions(env._manager_context, torch.tensor([1.0, 2.0])[:, None])
    derived = _counter_command(env).double
    derived.fill_(-1.0)

    env._refresh_sim_reads()
    env._manager_kernels.observe_kernel(state.obs)
    np.testing.assert_array_equal(derived[:, 0], [-1.0, -1.0])
    np.testing.assert_array_equal(state.obs.policy[:, 2], [-1.0, -1.0])

    env._execute_evaluate_kernel()
    np.testing.assert_allclose(derived[:, 0], [2.0, 4.0])
    env._manager_kernels.observe_kernel(state.obs)
    np.testing.assert_allclose(state.obs.policy[:, 2], [2.0, 4.0])


def test_command_term_updates_lifecycle_and_selected_reset_ids() -> None:
    env = _ManagerEnv(num_envs=3)
    env.initialize()
    state = env.state
    command = _counter_command(env).command
    np.testing.assert_array_equal(command, -1.0)

    command[:] = torch.tensor([[1.0], [2.0], [3.0]])
    action = env.action_terms["test"]
    state.terminated[:] = torch.tensor([False, True, False])
    env._reset_done_envs()

    np.testing.assert_array_equal(command[:, 0], [1.0, -1.0, 3.0])
    np.testing.assert_array_equal(np.flatnonzero(action.reset_flags[:, 0]), [1])
    assert tuple(term_field.name for term_field in fields(env.cfg.commands)) == ("counter",)


@pytest.mark.parametrize("compiled", [False, True])
def test_reset_passes_compact_episode_reset_in_selected_lane_order(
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

    @configclass
    class SnapshotCfg(SharedDataCfg):
        def __call__(self, ctx: BuildContext) -> torch.Tensor:
            return torch.full((ctx.num_envs,), -99.0)

    def record_episode(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        assert torch.compiler.is_compiling() == compiled
        ctx.shared["length"][env_ids] = ctx.episode_steps[env_ids].float()

    def record_action(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        ctx.shared["action"][env_ids] = ctx.actions["test"].current()[env_ids, 0]

    def step_number(ctx: ManagerContext) -> torch.Tensor:
        return ctx.episode_steps.float() + 1

    def record_sim(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        ctx.shared["command"][env_ids] = ctx.commands["counter"].command[env_ids, 0]

    @dataclass(frozen=True)
    class EpisodeCommand(_CounterCommand):
        def update(self, ctx: ManagerContext) -> None:
            # Preserve the lengths recorded by reset through initialization.
            pass

        def advance(self, ctx: ManagerContext) -> None:
            self.command[:, 0] = ctx.common_steps

        def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
            first = torch.ones(env_ids.numel())
            self.command[env_ids, 0] = torch.where(episode_reset, -first, -2.0 * first)
            self.double[env_ids, 0] = torch.where(
                episode_reset, ctx.shared["length"][env_ids], ctx.episode_steps[env_ids].float()
            )
            self.reward_sum[env_ids, 0] = ctx.common_steps.float()

    @configclass
    class EpisodeCommandCfg(CommandCfg):
        def __call__(self, ctx: BuildContext) -> CommandTerm:
            return EpisodeCommand(
                command=torch.zeros(ctx.num_envs, 1),
                double=torch.zeros(ctx.num_envs, 1),
                reward_sum=torch.zeros(ctx.num_envs, 1),
            )

    cfg = _ManagerEnvCfg(
        commands={"counter": EpisodeCommandCfg()},
        metrics={"step_number": FuncMetricCfg(func=step_number, reduce="mean")},
        shared={name: SnapshotCfg() for name in ("length", "action", "command")},
        events={
            "command": FuncEventCfg(mode="sim_reset", func=record_sim),
            "episode": FuncEventCfg(mode="episode_reset", func=record_episode),
            "action": FuncEventCfg(mode="episode_reset", func=record_action),
        },
    )
    env = ManagerEnv(cfg, num_envs=4)
    env.initialize()
    shared = env._manager_context.shared
    assert shared["length"].tolist() == [0, 0, 0, 0]
    assert shared["command"].tolist() == [-1, -1, -1, -1]
    shared["command"].zero_()
    command = env.command_terms["counter"].command
    command[:, 0] = torch.tensor([10.0, 20.0, 30.0, 40.0])
    env.state.episode_steps[:] = torch.tensor([3, 4, 5, 6])

    episode_ids, sim_ids = torch.tensor([3, 0]), torch.tensor([2])
    with torch.device("meta"), env.device_context():
        env.reset(episode_ids, sim_reset_ids=sim_ids)
    torch.testing.assert_close(command[:, 0], torch.tensor([-1.0, 20.0, -2.0, -1.0]))
    torch.testing.assert_close(env.state.episode_steps, torch.tensor([0, 4, 5, 0]))
    assert shared["length"].tolist() == [3, 0, 0, 6]
    assert shared["command"].tolist() == [-1, 0, -2, -1]
    assert env.command_terms["counter"].double[:, 0].tolist() == [3, 0, 5, 6]

    # A second pass reuses the schedule, but must not retain its previous mask.
    env.reset(torch.tensor([2]), sim_reset_ids=torch.tensor([0, 1]))
    torch.testing.assert_close(command[:, 0], torch.tensor([-2.0, -2.0, -1.0, -1.0]))

    # Overlapping public inputs reset the shared lane once as an episode.
    env.reset(torch.tensor([1]), sim_reset_ids=torch.tensor([1, 3]))
    torch.testing.assert_close(command[:, 0], torch.tensor([-2.0, -1.0, -1.0, -2.0]))

    # Automatic sim-only resets bypass the public reset method.
    env._sim_reset_requested[2] = True
    with torch.device("meta"), env.device_context():
        env._reset_done_envs()
    torch.testing.assert_close(command[:, 0], torch.tensor([-2.0, -1.0, -2.0, -2.0]))
    assert shared["length"].tolist() == [3, 4, 5, 6]
    assert shared["command"].tolist() == [-2, -1, -2, -2]

    env.physics_step = lambda: None
    env.step(torch.zeros(4, 1))
    shared["command"].zero_()
    state = env.step(torch.tensor([[0.0], [0.9], [0.0], [0.0]]))
    assert shared["length"].tolist() == [3, 2, 5, 6]
    assert shared["action"][1].item() == pytest.approx(0.9)
    assert shared["command"].tolist() == [0, -1, 0, 0]
    assert command[:, 0].tolist() == [1, -1, 1, 1]
    assert env.command_terms["counter"].double[1, 0] == 2
    assert env.command_terms["counter"].reward_sum[1, 0] == 2
    assert state.episode_steps.tolist() == [2, 0, 2, 2]
    ended = state.episode_metrics["step_number"]
    assert ended.total.tolist() == [0, 1.5, 0, 0]
    assert ended.count.tolist() == [0, 1, 0, 0]
    env.initialize()
    assert ended.total.tolist() == [1.5, 0, 1.5, 1.5]
    assert ended.count.tolist() == [1, 0, 1, 1]
    assert env.command_terms["counter"].double[:, 0].tolist() == [2, 0, 2, 2]
    assert env.common_steps == 2


def test_done_envs_reset_before_observation_and_preserve_transition_outputs() -> None:
    env = _ManagerEnv(num_envs=3)
    env.initialize()
    state = env.state
    state = env.step(torch.tensor([[0.25], [0.75], [0.25]], dtype=torch.float32))

    np.testing.assert_allclose(state.obs.policy[[0, 2], 0], 1.75)
    np.testing.assert_array_equal(state.obs.policy[1], [3.25, -1.0, 1.5, 1.0])
    np.testing.assert_allclose(state.reward, [0.005, 0.015, 0.005])
    np.testing.assert_array_equal(state.terminated, [False, True, False])
    assert env._compiled_manager_program is not None


@pytest.mark.parametrize("as_timeout", [True, False])
def test_manager_truncation_capability_follows_terms_not_duration(as_timeout: bool) -> None:
    cfg = _ManagerEnvCfg(
        max_episode_seconds=None if as_timeout else 0.01,
        terminations={"limit": _InjectedTerminationCfg(threshold=0.5, time_out=as_timeout)},
    )
    env = ManagerEnv(cfg, num_envs=2)
    env.physics_step = lambda: None
    assert env.has_truncation is as_timeout
    state = env.step(torch.tensor([[0.1], [0.9]]))
    assert state.truncated.tolist() == [False, as_timeout]
    assert state.terminated.tolist() == [False, not as_timeout]


def test_custom_timeout_replaces_step_limit_and_combines_with_failure() -> None:
    def lane(ctx: ManagerContext, index: int) -> torch.Tensor:
        return ctx.env_id == index

    cfg = _ManagerEnvCfg(
        max_episode_seconds=0.01,
        terminations={
            "clip": _InjectedTerminationCfg(threshold=0.5, time_out=True),
            "boundary": FuncTerminationCfg(func=lane, params={"index": 1}, time_out=True),
            "failure": FuncTerminationCfg(func=lane, params={"index": 2}),
        },
    )
    env = ManagerEnv(cfg, num_envs=3)
    env.physics_step = lambda: None
    state = env.step(torch.tensor([[0.1], [0.1], [0.9]]))
    assert state.terminated.tolist() == [False, False, True]
    assert state.truncated.tolist() == [False, True, True]
    assert state.metrics["clip"].tolist() == [False, False, True]
    assert state.episode_steps.tolist() == [1, 0, 0]
    assert state.final_obs.env_ids.tolist() == [1, 2]


def test_truncated_envs_reset_before_observation() -> None:
    env = _ManagerEnv(num_envs=2, max_episode_seconds=0.01)

    state = env.step(torch.full((2, 1), 0.25, dtype=torch.float32))

    np.testing.assert_array_equal(state.truncated, True)
    np.testing.assert_array_equal(state.episode_steps, 0)
    np.testing.assert_array_equal(state.obs.policy[:, 0], 1.75)
    np.testing.assert_allclose(state.reward, 0.005)


@pytest.mark.parametrize("with_value", [False, True])
def test_final_observations_capture_command_before_reset_and_survive_steps(with_value: bool) -> None:
    cfg = _ManagerEnvCfg(max_episode_seconds=0.03)
    if with_value:
        cfg.observations = {"policy": _ManagerPolicyObsCfg(), "value": _LanePolicyObsCfg()}
    env = ManagerEnv(cfg, num_envs=3)
    # No physics is needed: action/command terms encode observable state.
    env.physics_step = lambda: None
    env.initialize()
    initial = env.state
    assert initial.final_obs is None
    initial.episode_steps[:] = torch.tensor([2, 0, 2])
    env.command_terms["counter"].command[:] = 2.0
    state = env.step(torch.full((3, 1), 0.25, dtype=torch.float32))
    final = state.final_obs
    assert final is not None
    assert isinstance(final.env_ids, torch.Tensor)
    np.testing.assert_array_equal(final.env_ids, [0, 2])
    # Final observations capture the post-transition (post-advance) command.
    np.testing.assert_allclose(final.obs.policy[:, 1], 2.0 + env.cfg.ctrl_dt)
    np.testing.assert_allclose(state.obs.policy[[0, 2], 1], -1.0)
    np.testing.assert_allclose(state.obs.policy[1, 1], 2.0 + env.cfg.ctrl_dt)
    if with_value:
        np.testing.assert_array_equal(final.obs.value[:, 0], [0, 2])
    else:
        assert final.obs.value is None
        assert final.obs.value_or_policy is final.obs.policy
    assert final.obs.policy.data_ptr() != state.obs.policy.data_ptr()
    saved = final.obs.policy.clone()
    next_state = env.step(torch.full((3, 1), 0.25, dtype=torch.float32))
    assert next_state.final_obs is None
    assert state.final_obs is final
    env.step(torch.full((3, 1), 0.25, dtype=torch.float32))
    np.testing.assert_array_equal(final.obs.policy, saved)


def test_final_observation_preview_consumes_shared_default_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep this lifecycle test cheap while exercising the real compiled
    # observation schedule, not a replacement sampler.
    compile_torch = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: compile_torch(fn, backend="eager", fullgraph=True, dynamic=kwargs.get("dynamic")),
    )

    def noisy(ctx: ManagerContext) -> torch.Tensor:
        out = torch.zeros_like(ctx.env_id[:, None], dtype=torch.float32)
        add_uniform_noise(ctx, out, 0.25)
        return out

    @configclass
    class NoisyCfg(ObservationTermCfg):
        def __call__(self, ctx: BuildContext) -> ObsTerm:
            return ObsTerm(noisy)

    cfg = _ManagerEnvCfg(observations={"policy": {"noise": NoisyCfg()}})
    torch.manual_seed(31)
    expected_frames = [torch.rand(2, 1) * 0.5 - 0.25 for _ in range(5)]
    expected_task = torch.rand(8)
    expected_after = torch.get_rng_state().clone()
    torch.manual_seed(31)
    first, second = ManagerEnv(cfg, num_envs=2, seed=31), ManagerEnv(cfg, num_envs=2, seed=31)
    for env in (first, second):
        env.physics_step = lambda: None
        env.initialize()
    torch.testing.assert_close(first.state.obs.policy, expected_frames[0])
    torch.testing.assert_close(second.state.obs.policy, expected_frames[1])
    published = first.state.obs.policy.clone()
    before_preview = torch.get_rng_state().clone()
    final = first._capture_final_obs(torch.tensor([0], dtype=torch.long))
    assert not torch.equal(before_preview, torch.get_rng_state())
    torch.testing.assert_close(final.obs.policy, expected_frames[2][[0]])
    saved_final = final.obs.policy.clone()
    torch.testing.assert_close(first.state.obs.policy, published)
    first.compute_observation(first.state)
    torch.testing.assert_close(first.state.obs.policy, expected_frames[3])
    # Preview changes the next draw even for another environment instance.
    second.compute_observation(second.state)
    torch.testing.assert_close(second.state.obs.policy, expected_frames[4])
    torch.testing.assert_close(final.obs.policy, saved_final)
    torch.testing.assert_close(first._random.uniform((8,)), expected_task)
    assert torch.equal(expected_after, torch.get_rng_state())


@pytest.mark.parametrize("capture", [True, False])
def test_capture_request_preserves_seeded_noise_distribution_and_history(
    monkeypatch: pytest.MonkeyPatch, capture: bool
) -> None:
    compile_torch = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: compile_torch(fn, backend="eager", fullgraph=True))

    def noisy(ctx: ManagerContext) -> torch.Tensor:
        out = torch.zeros_like(ctx.env_id[:, None], dtype=torch.float32)
        add_uniform_noise(ctx, out, 0.25)
        return out

    @configclass
    class NoisyCfg(ObservationTermCfg):
        def __call__(self, ctx: BuildContext) -> ObsTerm:
            return ObsTerm(noisy)

    cfg = _ManagerEnvCfg(
        max_episode_seconds=0.02,
        observations={"policy": {"noise": NoisyCfg(history_length=3, flatten_history_dim=False)}},
    )

    def rollout() -> tuple[torch.Tensor, torch.Tensor]:
        env = ManagerEnv(cfg, num_envs=128, seed=31)
        env.physics_step = lambda: None
        torch.manual_seed(31)
        env.initialize()
        frames = [env.state.obs.policy[:, -1].clone()]
        for step in range(4):
            previous = env.state.obs.policy.clone()
            result = env.step(torch.zeros(128, 1), capture_final_obs=capture)
            window = result.obs.policy
            assert window.shape == (128, 3, 1)
            assert bool(result.truncated.all()) is (step % 2 == 1)
            if step % 2 == 1:
                assert (result.final_obs is not None) is capture
                torch.testing.assert_close(window, window[:, -1:].expand_as(window))
            else:
                assert result.final_obs is None
                torch.testing.assert_close(window[:, :-1], previous[:, 1:])
            frames.append(window[:, -1].clone())
        return torch.stack(frames), torch.get_rng_state().clone()

    first, first_rng = rollout()
    second, second_rng = rollout()
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert torch.equal(first_rng, second_rng)
    # Removing unused previews changes draw positions, not the noise law.
    assert bool((first >= -0.25).all() and (first <= 0.25).all())
    assert abs(float(first.mean())) < 0.025
    assert 0.015 < float(first.var()) < 0.027


def test_post_reset_observation_does_not_run_command_evaluation() -> None:
    env = _ManagerEnv(num_envs=3)
    env.initialize()
    state = env.state
    assert env._compiled_manager_program is not None
    action = env.action_terms["test"]
    assert isinstance(action, ActionTerm)
    env._action_manager.process_actions(env._manager_context, torch.tensor([0.25, 0.5, 0.75])[:, None])
    state.terminated[:] = torch.tensor([False, True, False])
    env._refresh_sim_reads()
    env._reset_done_envs()
    env.reset_observation(state, env_ids=torch.tensor([1]))

    np.testing.assert_array_equal(state.obs.policy[:, 2], 0.0)
    env._refresh_sim_reads()
    env._execute_evaluate_kernel()
    env._manager_kernels.observe_kernel(state.obs)

    np.testing.assert_allclose(state.obs.policy[:, 2], [0.5, 1.0, 1.5])


def test_repeated_termination_type_still_rejects_shared_metric_names() -> None:
    @configclass
    class DuplicateTerminationsCfg(ManagerTerminationsCfg):
        first: _InjectedTerminationCfg = _InjectedTerminationCfg(threshold=0.5)
        second: _InjectedTerminationCfg = _InjectedTerminationCfg(threshold=0.75)

    cfg = _ManagerEnvCfg(terminations=DuplicateTerminationsCfg())
    with pytest.raises(ValueError, match="Duplicate per-environment metric name"):
        ManagerEnv(cfg)


def test_shared_arrays_in_terms_are_writable() -> None:
    env = _ManagerEnv(num_envs=2)
    env.initialize()
    injected = env.observation_groups["policy"].terms[0].call

    assert isinstance(injected, ObservationTermCall)
    assert injected.args
    assert torch.is_tensor(injected.args[0].value.offset)


def test_observation_term_must_be_a_term_with_instance_compute() -> None:
    class _InvalidObservation:
        def compute(self, env_id: int, out: torch.Tensor) -> None:
            out[0] = env_id

    @configclass(kw_only=True)
    class _InvalidObservationCfg(ObservationTermCfg):
        def __call__(self, env: ManagerEnv) -> ObsTerm:
            del env
            return _InvalidObservation()

    @configclass
    class _InvalidPolicyCfg(ManagerObservationGroupCfg):
        terms: dict[str, ObservationTermCfg | None] = {"invalid": _InvalidObservationCfg()}

    @configclass
    class _InvalidObservationsCfg(ManagerObservationsCfg):
        policy: _InvalidPolicyCfg = _InvalidPolicyCfg()

    env = _ManagerEnv(num_envs=1)
    env.initialize()
    cfg = ManagerBasedEnvCfg(observations=_InvalidObservationsCfg())
    with pytest.raises(TypeError, match="must return ObsTerm"):
        create_observation_groups(
            cfg,
            env._compiled_manager_program.context,
            resolve_observation_calls(assemble_observation_terms(cfg, env._build_context)),
        )

    def _static_observation(ctx: ManagerContext) -> torch.Tensor:
        return ctx.env_id[:, None].to(torch.float32)

    @configclass(kw_only=True)
    class _StaticObservationCfg(ObservationTermCfg):
        def __call__(self, env: ManagerEnv) -> ObsTerm:
            del env
            return ObsTerm(_static_observation)

    @configclass
    class _StaticPolicyCfg(ManagerObservationGroupCfg):
        terms: dict[str, ObservationTermCfg | None] = {"static": _StaticObservationCfg()}

    @configclass
    class _StaticObservationsCfg(ManagerObservationsCfg):
        policy: _StaticPolicyCfg = _StaticPolicyCfg()

    cfg = ManagerBasedEnvCfg(observations=_StaticObservationsCfg())
    static_groups = create_observation_groups(
        cfg,
        env._compiled_manager_program.context,
        resolve_observation_calls(assemble_observation_terms(cfg, env._build_context)),
    )
    assert static_groups["policy"].terms[0].call.function is _static_observation


def test_dispatch_term_parameter_names_are_not_constrained() -> None:
    def _renamed_reward(context: ManagerContext):
        return context.actions["test"].current()[:, 0] * 2.0

    @configclass(kw_only=True)
    class _RenamedRewardCfg(RewardTermCfg):
        def __call__(self, env: ManagerEnv) -> RewardTerm:
            del env
            return RewardTerm(_renamed_reward)

    @configclass
    class _RenamedRewardsCfg(ManagerRewardsCfg):
        renamed: _RenamedRewardCfg = _RenamedRewardCfg(weight=1.0)

    env = ManagerEnv(_ManagerEnvCfg(rewards=_RenamedRewardsCfg()), num_envs=2)
    env.initialize()
    state = env.state
    actions = torch.full((env.num_envs, 1), 0.5, dtype=torch.float32)
    env.apply_action(actions, state)
    env.compute_transition(state)

    np.testing.assert_allclose(state.reward, 2.0 * 0.5 * env.cfg.ctrl_dt)


def test_nested_kernel_data_metrics_are_materialized_and_collected() -> None:
    env = _ManagerEnv(num_envs=2)
    command = _counter_command(env)
    state = env.step(torch.zeros((2, 1), dtype=torch.float32))

    # The nested gauge was materialized at construction and registered under
    # its declared name; the advance hook wrote through it.
    assert "counter_step_sum" in env._metrics_manager.metrics
    assert env._metrics_manager.metrics["counter_step_sum"].data_ptr() == command.gauges.step_sum.data_ptr()
    assert command.gauges.step_sum.item() == 1.0
    assert state.metrics["counter_step_sum"].item() == 1.0
    assert state.process_metrics()["counter_step_sum"] == 1.0


def test_context_reward_mirrors_state_reward_in_advance_hook() -> None:
    env = _ManagerEnv(num_envs=2)
    command = _counter_command(env)
    first = env.step(torch.full((2, 1), 0.1, dtype=torch.float32))
    assert env._compiled_manager_program is not None
    context = env._compiled_manager_program.context
    first_reward = first.reward.clone()
    # The mirror shares storage with the state reward from birth, and the
    # advance hook already saw the transition the evaluate kernel just wrote
    # (not the previous step's total).
    assert context.reward is first.reward
    np.testing.assert_allclose(command.reward_sum[:, 0], first_reward)
    np.testing.assert_allclose(context.reward, first_reward)

    second = env.step(torch.full((2, 1), 0.2, dtype=torch.float32))
    assert context.reward is second.reward
    np.testing.assert_allclose(command.reward_sum[:, 0], first_reward + second.reward)


def _termination_penalty(ctx: ManagerContext) -> torch.Tensor:
    return -ctx.terminated.float()


@configclass(kw_only=True)
class _TerminationPenaltyCfg(RewardTermCfg):
    def __call__(self, env: ManagerEnv) -> RewardTerm:
        del env
        return RewardTerm(_termination_penalty)


@configclass
class _OrderRewardsCfg(ManagerRewardsCfg):
    source: _InjectedRewardCfg = _InjectedRewardCfg(weight=2.0)
    # ctrl_dt is 0.01, so weight 100.0 makes the weighted penalty exactly
    # -1.0 on terminated lanes.
    penalty: _TerminationPenaltyCfg = _TerminationPenaltyCfg(weight=100.0)


class _OrderEnv(_ManagerEnv):
    def __init__(self) -> None:
        ManagerEnv.__init__(self, _ManagerEnvCfg(rewards=_OrderRewardsCfg()), 2, seed=1)


def test_reward_terms_read_the_current_transition_termination() -> None:
    """Terminations run before rewards, so ctx.terminated is current, not stale.

    A termination-penalty reward must see this step's termination union:
    zero while neither this nor the previous transition terminated, and the
    full penalty on the terminating step itself.
    """
    env = _OrderEnv()
    env.initialize()
    env.step(torch.zeros((2, 1), dtype=torch.float32))
    assert not env.state.terminated.any()
    torch.testing.assert_close(env.state.reward_terms["penalty"], torch.zeros(2))

    env.step(torch.full((2, 1), 0.9, dtype=torch.float32))
    assert env.state.terminated.all()
    torch.testing.assert_close(env.state.reward_terms["penalty"], torch.full((2,), -1.0))


@pytest.mark.parametrize("override", [None, 0, 1, 3])
def test_term_histories_and_group_override(override: int | None) -> None:
    group = _ManagerPolicyObsCfg(
        history_length=override,
        terms={
            "injected": _InjectedObservationCfg(action_gain=3.0, history_length=2),
            "derived": _DerivedObservationCfg(history_length=3),
            "lane": _LaneObservationCfg(),
        },
    )
    env = ManagerEnv(_ManagerEnvCfg(observations={"policy": group}), num_envs=2)
    env.physics_step = lambda: None
    env.initialize()
    env.step(torch.full((2, 1), 0.1))
    state = env.step(torch.full((2, 1), 0.2))
    lengths = (2, 3, 1) if override is None else (max(1, override),) * 3
    parts = state.obs.policy.split([2 * lengths[0], lengths[1], lengths[2]], dim=-1)
    torch.testing.assert_close(parts[0][:, -2], torch.full((2,), 1.6))
    torch.testing.assert_close(parts[1][:, -1], torch.full((2,), 0.4))
    torch.testing.assert_close(parts[2][:, -1], torch.arange(2, dtype=torch.float32))
    assert env.observation_spec.policy.space.shape == (sum((2 * lengths[0], *lengths[1:])),)
    assert env.observation_spec.policy.history_length == 1
    if override is None:
        torch.testing.assert_close(
            parts[0][0], torch.tensor([1.3, -1 + env.cfg.ctrl_dt, 1.6, -1 + 2 * env.cfg.ctrl_dt])
        )
        torch.testing.assert_close(parts[1][0], torch.tensor([0.0, 0.2, 0.4]))


@pytest.mark.parametrize("length", [0, 1, 3])
def test_nonflattened_group_history_matches_observation_spec(length: int) -> None:
    env = ManagerEnv(
        _ManagerEnvCfg(observations={"policy": _ManagerPolicyObsCfg(history_length=length, flatten_history_dim=False)}),
        num_envs=2,
    )
    env.physics_step = lambda: None
    env.initialize()
    shape = (4,) if length == 0 else (length, 4)
    assert env.observation_spec.policy.space.shape == shape
    assert env.observation_spec.policy.frame_space.shape == (4,)
    assert env.observation_spec.policy.history_length == max(1, length)
    assert env.state.obs.policy.shape == (2, *shape)
    env.step(torch.full((2, 1), 0.1))
    final = env._observation_manager.preview(torch.tensor([1]))
    assert final.obs.policy.shape == (1, *shape)


def test_incompatible_nonflattened_term_histories_fail_at_config_boundary() -> None:
    group = _ManagerPolicyObsCfg(
        terms={
            "injected": _InjectedObservationCfg(action_gain=3.0, history_length=3, flatten_history_dim=False),
            "derived": _DerivedObservationCfg(),
            "lane": _LaneObservationCfg(),
        }
    )
    with pytest.raises(ValueError, match="cannot concatenate"):
        ManagerEnv(_ManagerEnvCfg(observations={"policy": group}), num_envs=2).initialize()


def test_reinitialize_reuses_program_and_runtime_but_resets_state() -> None:
    cfg = ManagerBasedEnvCfg(
        scene=SceneCfg(),
        actions={"test": _TestActionCfg()},
        commands={},
        observations={"policy": {"lane": _LaneObservationCfg()}},
    )
    env = ManagerEnv(cfg, num_envs=2)
    first = env.initialize().obs.policy.clone()
    program = env._compiled_manager_program
    runtime = env._torch_executor
    env.step(torch.ones(2, 1))
    reset = env.initialize()
    assert env._compiled_manager_program is program
    assert env._torch_executor is runtime
    torch.testing.assert_close(reset.obs.policy, first)
    assert not reset.episode_steps.any()
    assert not reset.terminated.any()


def test_public_runtime_mappings_are_structurally_read_only() -> None:
    env = ManagerEnv(
        ManagerBasedEnvCfg(
            scene=SceneCfg(),
            actions={"test": _TestActionCfg()},
            commands={},
            observations={"policy": {"lane": _LaneObservationCfg()}},
        ),
        num_envs=2,
    )
    env.initialize()
    assert env.action_terms["test"] is env._action_manager.terms["test"]
    assert env.observation_groups["policy"] is env._observation_manager.groups["policy"]
    for mapping in (env.action_terms, env.command_terms, env.observation_groups):
        with pytest.raises(TypeError):
            mapping["unexpected"] = None
    with pytest.raises(TypeError):
        del env.action_terms["test"]
    env.step(torch.zeros(2, 1))
