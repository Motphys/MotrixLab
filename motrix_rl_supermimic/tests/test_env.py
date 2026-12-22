# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""MBRL replay contracts over real Manager schedules and CPU simulator I/O."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace

import pytest
import torch
from _helpers import ReferenceContextCfg, make_toy, make_toy_task
from _supermimic_toy import (
    POSITION,
    TARGETS,
    VELOCITY,
    ToyEnvCfg,
    ToyWorldStateCfg,
    _flat_state,
    _ToyCommand,
    _ToyCommandCfg,
    _VelocityActionCfg,
)
from gymnasium.spaces import Box
from motrix_rl_supermimic.env import SuperMimicEnv
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.transitions import Transitions
from motrix_rl_supermimic.world_context import WorldContextTerm, WorldContextTermCfg
from motrix_rl_supermimic.world_state import EuclideanState, StateTerm

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm, build_action
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.sim.read import DofPositionQuery, SimDataQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector


@dataclass(frozen=True, slots=True)
class _MutatingCommand(_ToyCommand):
    def update(self, ctx: ManagerContext) -> None:
        super(_MutatingCommand, self).update(ctx)
        self.context.add_(3)
        self.sim["state"].add_(0.5)


@configclass
class _MutatingCommandCfg(_ToyCommandCfg):
    @property
    def simbinding(self) -> dict[str, SimDataQuery]:
        return {"state": DofPositionQuery()}

    def __call__(self, ctx: BuildContext) -> _MutatingCommand:
        command = super().__call__(ctx)
        return _MutatingCommand(
            command=command.command,
            frame=command.frame,
            context=torch.full((ctx.num_envs, 1), 2.0),
            targets=command.targets,
        )


def _capture_position_and_previous_action(ctx: ManagerContext, out: torch.Tensor, *, position: torch.Tensor) -> None:
    out.copy_(torch.cat((position, ctx.actions["velocity"].current()), -1))


@configclass
class _PhysicalContextCfg(WorldContextTermCfg):
    def __call__(self, ctx: BuildContext) -> WorldContextTerm:
        return WorldContextTerm(
            2, _capture_position_and_previous_action, (1.0, -2.0), (2.0, 4.0), {"position": POSITION}
        )


def test_named_context_terms_derive_width_and_capture_live_partial_reset_data(dynamo_eager: None) -> None:
    cfg = ToyEnvCfg(world_model_context={"reference": ReferenceContextCfg(), "physical": _PhysicalContextCfg()})
    cfg.commands["reference"] = _MutatingCommandCfg()
    env = make_toy(cfg=cfg, num_envs=2)
    env.reset()
    task = ImaginedTask(cfg.for_imagined(), "cpu")
    assert task.world_context.size == env.world_context.size == 3
    assert env.world_context.slices == task.world_context.slices == {"reference": slice(0, 1), "physical": slice(1, 3)}
    env.command_terms["reference"].context.copy_(torch.tensor([[2.0], [4.0]]))
    env.sim.position.copy_(torch.tensor([[0.2], [-0.3]]))
    env._sim_reads.execute()
    first = env.snapshot_transition(env.step(torch.tensor([[0.1], [-0.2]])))
    torch.testing.assert_close(first["xi"], torch.tensor([[2.0, 0.2, 0.0], [4.0, -0.3, 0.0]]))
    expected_normalized = (first["xi"] - torch.tensor([0.0, 1.0, -2.0])) / torch.tensor([1.0, 2.0, 4.0])
    torch.testing.assert_close(task.heads.normalize_context(first["xi"]), expected_normalized)
    env.reset(torch.tensor([1]))
    reference_before = env.command_terms["reference"].context.clone()
    position_before = env._sim_reads.view(env._term_query_keys[POSITION]).clone()
    previous_before = env.action_terms["velocity"].current().clone()
    expected = torch.cat((reference_before, position_before, previous_before), -1)
    second = env.snapshot_transition(env.step(torch.zeros(2, 1)))
    torch.testing.assert_close(second["xi"], expected)
    assert second["xi"][1, 0].item() == second["xi"][1, 2].item() == 0.0
    # The earlier replay row owns its inputs even as reset and command updates mutate live data.
    torch.testing.assert_close(first["xi"], torch.tensor([[2.0, 0.2, 0.0], [4.0, -0.3, 0.0]]))


@pytest.mark.parametrize("context_only", [False, True], ids=["world-state-only", "world-context-only"])
def test_capture_compiles_queries_without_numerical_term_consumers(dynamo_eager: None, context_only: bool) -> None:
    def action_only(ctx: ManagerContext) -> torch.Tensor:
        return ctx.actions["velocity"].current()

    cfg = ToyEnvCfg()
    cfg.observations = {
        "policy": {"action": FuncObservationCfg(func=action_only)},
        "goal": cfg.observations["goal"],
    }
    cfg.rewards = {}
    cfg.terminations = {}
    if context_only:

        def zero_state(action: torch.Tensor) -> torch.Tensor:
            return action.new_zeros((action.shape[0], 2))

        @configclass
        class ActionStateCfg(ToyWorldStateCfg):
            def __call__(self, ctx: BuildContext) -> StateTerm:
                return StateTerm(zero_state, torch.empty(ctx.num_envs), representation=EuclideanState(size=2))

        cfg.world_model_state = {"joint": ActionStateCfg()}
        cfg.world_model_context = {"physical": _PhysicalContextCfg()}
    env = make_toy(cfg=cfg, num_envs=2)
    env.reset()
    expected_queries = {POSITION} if context_only else {POSITION, VELOCITY}
    assert {env._sim_reads.query(key) for key in env._sim_reads.keys} == expected_queries
    action = torch.tensor([[0.1], [-0.2]])
    env.step(action)
    transition = env.snapshot_transition(env.step(action))
    if context_only:
        torch.testing.assert_close(transition["xi"], torch.cat((action * cfg.sim_substeps, action), -1))
    else:
        torch.testing.assert_close(transition["s1"], torch.cat((2 * action * cfg.sim_substeps, action), -1))


def test_term_factories_follow_default_device() -> None:
    cfg = ToyEnvCfg()
    ctx = BuildContext(cfg=cfg, actions={}, commands={}, num_envs=2, seed=0)
    with torch.device("meta"):
        command = _ToyCommandCfg()(ctx)
        action_cfg = _VelocityActionCfg()
        space = action_cfg.action_space(model={})
        action = build_action(action_cfg, ctx, model={}, name="velocity", space=space)
    for tensor in (command.command, command.frame, command.context, command.targets, action.current()):
        assert tensor.device.type == "meta"


def test_task_assembly_scopes_device_without_changing_callers_default() -> None:
    cfg = ToyEnvCfg()
    with torch.device("meta"):
        task = ImaginedTask(cfg.for_imagined(), "cpu")
        assert torch.empty(0).device.type == "meta"
    assert task.world_context.center.device.type == "cpu"
    assert task.heads.goal(task.contexts.reference_context(torch.tensor([0]))).device.type == "cpu"


@pytest.fixture()
def dynamo_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    compile = torch.compile

    def eager(function, **kwargs):
        kwargs.pop("options", None)
        return compile(function, backend="eager", **kwargs)

    monkeypatch.setattr(torch, "compile", eager)


@pytest.fixture()
def env(dynamo_eager: None) -> ManagerEnv:
    manager = make_toy(num_envs=3, cfg=ToyEnvCfg(goal_frames=3))
    manager.reset()
    return manager


def test_registered_toy_uses_configured_backend_and_records_transition(dynamo_eager: None) -> None:
    from _supermimic_toy import register

    from motrix_env_core import registry

    register()
    manager = registry.make("supermimic-toy", num_envs=2)
    manager.reset()
    result = manager.step(torch.full((2, 1), 0.1))
    transition = manager.snapshot_transition(result)
    assert transition["ep_step"].tolist() == [0, 0]
    assert transition["f"].tolist() == [1, 1]
    torch.testing.assert_close(transition["s1"][:, 0], torch.full((2,), 0.1 * manager.cfg.sim_substeps))
    imagined = ImaginedTask(manager.cfg.for_imagined(), "cpu")
    torch.testing.assert_close(
        transition["r"],
        imagined.heads.reward(
            imagined.contexts.context(
                manager.command_terms["reference"].frame,
                state=transition["s1"],
                action=transition["a"],
                previous=transition["a_prev"],
                xi=transition["s1"].new_zeros(
                    (*(manager.command_terms["reference"].frame).shape, imagined.world_context.size)
                ),
            )
        ),
    )


def test_transition_dispatch_captures_before_command_mutation(dynamo_eager: None) -> None:
    cfg = ToyEnvCfg()
    cfg.world_model_context = {"reference": ReferenceContextCfg()}
    cfg.commands["reference"] = _MutatingCommandCfg()
    env = make_toy(cfg=cfg, num_envs=2)
    env.reset()
    env.command_terms["reference"].context.fill_(2.0)
    action = torch.full((2, 1), 0.1)
    transition = env.snapshot_transition(env.step(action))
    # The initial command update already mutates the physical view once.
    torch.testing.assert_close(transition["s"], torch.tensor([[0.5, 0.0], [0.5, 0.0]]))
    # Physics refresh replaces the mutated read view with the real endpoint.
    torch.testing.assert_close(transition["s1"][:, 0], action[:, 0] * cfg.sim_substeps)
    torch.testing.assert_close(transition["s1"][:, 1], action[:, 0])
    torch.testing.assert_close(transition["xi"], torch.full((2, 1), 2.0))
    torch.testing.assert_close(env.command_terms["reference"].context, torch.full((2, 1), 5.0))
    assert transition["f"].tolist() == [1, 1]
    assert env.command_terms["reference"].frame.tolist() == [2, 2]
    torch.testing.assert_close(transition["a"], action)
    torch.testing.assert_close(transition["a_prev"], torch.zeros_like(action))
    # The observation sees the command-mutated views; replay keeps the physical endpoint.
    torch.testing.assert_close(env._sim_reads.view(env._term_query_keys[POSITION])[:, 0], transition["s1"][:, 0] + 0.5)
    torch.testing.assert_close(env.state.obs["goal"], torch.full((2, cfg.goal_frames), TARGETS[2]))


@dataclass(frozen=True)
class _AuxiliaryAction(ActionTerm):
    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        pass


@configclass
class _AuxiliaryActionCfg(ActionCfg):
    actuators: ActuatorSelector | None = None

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> Box:
        return Box(-1.0, 1.0, (2,))

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        return _AuxiliaryAction()


def test_term_widths_drive_real_and_learner_assembly(dynamo_eager: None, tmp_path) -> None:
    from motrix_rl_supermimic.config import AgentCfg, SuperMimicCfg, TrainerCfg
    from motrix_rl_supermimic.learner import Learner

    from motrix_env_core.manager.observations import ObservationTermCfg, ObsTerm

    def observe(ctx: ManagerContext, width: int) -> torch.Tensor:
        return torch.full((ctx.env_id.numel(), width), 2.0, device=ctx.env_id.device)

    @configclass(kw_only=True)
    class Observation(ObservationTermCfg):
        width: int

        def __call__(self, ctx: BuildContext) -> ObsTerm:
            return ObsTerm(observe, self.width)

    cfg = ToyEnvCfg()
    original = ImaginedTask(cfg.for_imagined(), "cpu")
    cfg.goal_frames = 1
    cfg.actions = {"auxiliary": _AuxiliaryActionCfg(), **cfg.actions}
    cfg.observations["policy"] = {"features": Observation(width=6)}
    cfg.observations["value"] = {"features": Observation(width=5)}
    cfg.observations["goal"] = {"features": Observation(width=7)}
    env = make_toy(cfg=cfg, num_envs=2)
    env.reset()
    result = env.state
    task = ImaginedTask(cfg.for_imagined(), "cpu")
    assert task.world_state.size == original.world_state.size
    assert task.world_context.size == original.world_context.size
    assert task.heads.action_dim == original.heads.action_dim + 2 == env.action_space.shape[0]
    assert task.heads.observation_dim == result.obs.policy.shape[-1] == 6
    assert task.heads.critic_observation_dim == result.obs.value.shape[-1] == 5
    assert task.heads.goal_dim == result.obs["goal"].shape[-1] == 7
    learner = Learner(
        SuperMimicCfg(
            agent=AgentCfg(hidden=8, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
            trainer=TrainerCfg(
                amp="none",
                compile_wm_norms=False,
                compile_actor_kernel=False,
                compile_wm_kernel=False,
                cuda_graph_wm_loss=False,
                cuda_graph_actor_loss=False,
                cuda_graph_critic_step=False,
                overlap_wm=False,
            ),
        ),
        task,
        2,
        cfg.ctrl_dt,
        "cpu",
        tmp_path,
    )
    action = learner.pi(result.obs.policy[:, None], result.obs["goal"])
    assert action.shape == (env.num_envs, task.heads.action_dim)
    assert learner.pi.obs_norm.mean.shape[-1] == task.heads.observation_dim
    assert learner.pi.goal_norm.mean.shape[-1] == task.heads.goal_dim
    assert learner.critic.norm.mean.shape[-1] == task.heads.critic_observation_dim + task.heads.goal_dim
    transition = env.snapshot_transition(env.step(action.detach()))
    learner.buffer.add(Transitions.from_dict(transition))
    torch.testing.assert_close(learner.buffer.data["a"][0], action.detach())
    state = torch.zeros(env.num_envs, task.world_state.size)
    predicted = learner.wm(state, action, torch.empty(env.num_envs, task.world_context.size))
    assert predicted.shape == state.shape


def test_transition_action_history_follows_manager_slices_and_partial_reset(dynamo_eager: None) -> None:
    cfg = ToyEnvCfg()
    cfg.actions = {"auxiliary": _AuxiliaryActionCfg(), **cfg.actions}
    env = make_toy(cfg=cfg, num_envs=2)
    env.reset()
    first = torch.tensor([[0.2, -0.3, 0.1], [-0.4, 0.5, -0.1]])
    snapshot = env.snapshot_transition(env.step(first))
    torch.testing.assert_close(snapshot["a"], first)
    torch.testing.assert_close(snapshot["a_prev"], torch.zeros_like(first))
    second = -first
    snapshot = env.snapshot_transition(env.step(second))
    torch.testing.assert_close(snapshot["a"], second)
    torch.testing.assert_close(snapshot["a_prev"], first)
    env.reset(torch.tensor([1]))
    snapshot = env.snapshot_transition(env.step(first))
    expected_previous = second.clone()
    expected_previous[1] = 0
    torch.testing.assert_close(snapshot["a"], first)
    torch.testing.assert_close(snapshot["a_prev"], expected_previous)


def test_transition_frame_uses_selected_reference_command_before_update(dynamo_eager: None) -> None:
    cfg = ToyEnvCfg(reference_command="timeline")
    cfg.commands["timeline"] = _ToyCommandCfg()
    env = make_toy(cfg=cfg, num_envs=2)
    env.reset()
    reference = env.command_terms["timeline"]
    reference.frame.copy_(torch.tensor([1, 2]))
    snapshot = env.snapshot_transition(env.step(torch.zeros(2, 1)))
    assert snapshot["f"].tolist() == [1, 2]
    assert reference.frame.tolist() == [2, 3]
    assert env.command_terms["reference"].frame.tolist() == [2, 2]


@configclass
class _InvalidFrameCommandCfg(_ToyCommandCfg):
    def __call__(self, ctx: BuildContext) -> _ToyCommand:
        return replace(super().__call__(ctx), frame=torch.zeros(ctx.num_envs))


def test_reference_command_rejects_non_integer_frame() -> None:
    cfg = ToyEnvCfg()
    cfg.commands["reference"] = _InvalidFrameCommandCfg()
    # Keep observation inference independent of the invalid frame so this
    # isolates the reference-command boundary validation.
    frame_independent = replace(cfg.observations["policy"], history_length=0, flatten_history_dim=True)
    cfg.observations["value"] = frame_independent
    cfg.observations["goal"] = frame_independent
    with pytest.raises(ValueError, match="ReferenceCommand.frame"):
        make_toy(cfg=cfg, num_envs=2)


def test_initial_observation_and_learner_task(env: SuperMimicEnv) -> None:
    imagined = ImaginedTask(env.cfg.for_imagined(), "cpu")
    assert imagined.world_state.size == env.world_state.size
    assert imagined.world_context.size == env.world_context.size
    # A full reset publishes commands after their initial update.
    assert env.command_terms["reference"].frame.tolist() == [1, 1, 1]
    assert env.observation_spec.policy.space.shape == (
        imagined.heads.observation_dim * imagined.heads.observation_spec.policy.history_length,
    )
    assert env.observation_spec.value_or_policy.space.shape == (imagined.heads.critic_observation_dim,)
    assert env.action_space.shape == (imagined.heads.action_dim,)
    assert env.observation_spec["goal"].space.shape == (imagined.heads.goal_dim,)
    assert imagined.heads.observation_spec["goal"].space.shape == env.observation_spec["goal"].space.shape
    torch.testing.assert_close(
        env.state.obs["goal"],
        imagined.heads.goal(imagined.contexts.reference_context(env.command_terms["reference"].frame)),
    )
    torch.testing.assert_close(env.command_terms["reference"].context, torch.zeros(3, 0))
    torch.testing.assert_close(env.action_terms["velocity"].current(), torch.zeros(3, 1))
    torch.testing.assert_close(
        env.state.obs.value,
        imagined.heads.critic_observation(
            imagined.contexts.context(
                env.command_terms["reference"].frame,
                state=_flat_state(
                    env._sim_reads.view(env._term_query_keys[POSITION]),
                    env._sim_reads.view(env._term_query_keys[VELOCITY]),
                ),
                action=(
                    _flat_state(
                        env._sim_reads.view(env._term_query_keys[POSITION]),
                        env._sim_reads.view(env._term_query_keys[VELOCITY]),
                    )
                ).new_zeros((*env.command_terms["reference"].frame.shape, imagined.heads.action_dim)),
                previous=(
                    _flat_state(
                        env._sim_reads.view(env._term_query_keys[POSITION]),
                        env._sim_reads.view(env._term_query_keys[VELOCITY]),
                    )
                ).new_zeros((*env.command_terms["reference"].frame.shape, imagined.heads.action_dim)),
                xi=env.command_terms["reference"].context,
            )
        ),
    )
    torch.testing.assert_close(
        env.state.obs.policy[:, -imagined.heads.observation_dim :],
        imagined.heads.observation(
            imagined.contexts.context(
                env.command_terms["reference"].frame,
                state=_flat_state(
                    env._sim_reads.view(env._term_query_keys[POSITION]),
                    env._sim_reads.view(env._term_query_keys[VELOCITY]),
                ),
                action=env.action_terms["velocity"].current(),
                previous=env.action_terms["velocity"].previous(),
                xi=env.command_terms["reference"].context,
            )
        ),
        atol=1e-3,
        rtol=0,
    )


@pytest.mark.parametrize("substeps", [1, 2])
@pytest.mark.parametrize("mutate_cfg", [False, True])
def test_shared_heads_frame_reward_units_and_action_history(
    dynamo_eager: None, substeps: int, mutate_cfg: bool
) -> None:
    dt = ToyEnvCfg().sim.dt * substeps
    cfg = ToyEnvCfg(ctrl_dt=dt * 2 if mutate_cfg else dt)
    cfg.ctrl_dt = dt
    env = make_toy(cfg=cfg, num_envs=3)
    env.reset()
    expected_position = torch.zeros(3)
    previous = torch.zeros(3, 1)
    for step, value in enumerate((0.1, -0.2, 0.05, 0.0, 0.1)):
        action = torch.full((3, 1), value)
        env.step(action)
        transition = env.snapshot_transition(env.state)
        expected_position += value * substeps
        torch.testing.assert_close(
            _flat_state(
                env._sim_reads.view(env._term_query_keys[POSITION]), env._sim_reads.view(env._term_query_keys[VELOCITY])
            )[:, 0],
            expected_position,
        )
        torch.testing.assert_close(
            _flat_state(
                env._sim_reads.view(env._term_query_keys[POSITION]), env._sim_reads.view(env._term_query_keys[VELOCITY])
            )[:, 1],
            action[:, 0],
        )
        torch.testing.assert_close(env.action_terms["velocity"].current(), action)
        assert env.command_terms["reference"].frame.tolist() == [(step + 2) % len(TARGETS)] * 3
        assert transition["f"].tolist() == [(step + 1) % len(TARGETS)] * 3
        assert transition["ep_step"].tolist() == [step] * 3
        torch.testing.assert_close(transition["a_prev"], previous)
        imagined = ImaginedTask(env.cfg.for_imagined(), "cpu")
        torch.testing.assert_close(
            transition["r"],
            imagined.heads.reward(
                imagined.contexts.context(
                    env.command_terms["reference"].frame,
                    state=transition["s1"],
                    action=action,
                    previous=previous,
                    xi=transition["s1"].new_zeros(
                        (*env.command_terms["reference"].frame.shape, imagined.world_context.size)
                    ),
                )
            ),
        )
        imagined = ImaginedTask(env.cfg.for_imagined(), "cpu")
        torch.testing.assert_close(
            env.state.obs.policy[:, -imagined.heads.observation_dim :],
            imagined.heads.observation(
                imagined.contexts.context(
                    env.command_terms["reference"].frame,
                    state=_flat_state(
                        env._sim_reads.view(env._term_query_keys[POSITION]),
                        env._sim_reads.view(env._term_query_keys[VELOCITY]),
                    ),
                    action=action,
                    previous=action,
                    xi=env.command_terms["reference"].context,
                )
            ),
            atol=1e-3,
            rtol=0,
        )
        previous = action.clone()


def test_partial_autoreset_preserves_terminal_snapshots_and_live_rows(env: SuperMimicEnv) -> None:
    env.step(torch.tensor([[0.1], [0.2], [0.3]]))
    env.sim.position[1] = 2.5
    env._sim_reads.execute()
    action = torch.tensor([[0.05], [0.1], [-0.05]])
    result = env.step(action)
    transition = env.snapshot_transition(env.state)
    assert result.terminated.tolist() == [False, True, False]
    assert result.truncated.tolist() == [False, False, False]
    assert transition["done"].tolist() == [False, True, False]
    assert transition["ep_step"].tolist() == [1, 1, 1]
    assert transition["s1"][1, 0] > 2.5
    assert _flat_state(
        env._sim_reads.view(env._term_query_keys[POSITION]), env._sim_reads.view(env._term_query_keys[VELOCITY])
    )[1, :].tolist() == [0.0, 0.0]
    assert env.command_terms["reference"].frame.tolist() == [3, 0, 3]
    torch.testing.assert_close(
        result.obs["goal"], torch.tensor([TARGETS[3], TARGETS[0], TARGETS[3]])[:, None].expand(-1, env.cfg.goal_frames)
    )
    torch.testing.assert_close(env.action_terms["velocity"].current(), torch.tensor([[0.05], [0.0], [-0.05]]))
    assert env.sim.reset_rows[-1].tolist() == [1]
    torch.testing.assert_close(
        result.obs.policy[1].reshape(-1, 4), torch.tensor([[0.0, 1.0, 0.0, 0.0]]).expand(2, -1), atol=1e-3, rtol=0
    )
    frozen = {key: value.clone() for key, value in transition.items()}
    action.fill_(0.7)
    env.step(torch.zeros(3, 1))
    for key, expected in frozen.items():
        torch.testing.assert_close(transition[key], expected)
    assert env.snapshot_transition(env.state)["ep_step"].tolist() == [2, 0, 2]
    assert env.snapshot_transition(env.state)["a_prev"][1].item() == 0.0


def test_public_partial_reset_uses_manager_actions_commands_and_read_program(env: SuperMimicEnv) -> None:
    env.step(torch.full((3, 1), 0.2))
    before = _flat_state(
        env._sim_reads.view(env._term_query_keys[POSITION]), env._sim_reads.view(env._term_query_keys[VELOCITY])
    ).clone()
    state = env.reset(torch.tensor([0, 2]))
    assert state.episode_steps.tolist() == [0, 1, 0]
    torch.testing.assert_close(
        _flat_state(
            env._sim_reads.view(env._term_query_keys[POSITION]), env._sim_reads.view(env._term_query_keys[VELOCITY])
        )[[0, 2]],
        torch.zeros(2, env.world_state.size),
    )
    torch.testing.assert_close(
        _flat_state(
            env._sim_reads.view(env._term_query_keys[POSITION]), env._sim_reads.view(env._term_query_keys[VELOCITY])
        )[1],
        before[1],
    )
    assert env.command_terms["reference"].frame.tolist() == [0, 2, 0]
    assert env.action_terms["velocity"].current()[:, 0].tolist() == pytest.approx([0.0, 0.2, 0.0])
    env.step(torch.full((3, 1), 0.1))
    assert env.command_terms["reference"].frame.tolist() == [1, 3, 1]
    assert env.snapshot_transition(env.state)["a_prev"][:, 0].tolist() == pytest.approx([0.0, 0.2, 0.0])


def test_simulator_only_reset_preserves_counter_and_latest_snapshot(env: SuperMimicEnv) -> None:
    first = env.step(torch.full((3, 1), 0.1))
    retained = env.snapshot_transition(first)
    steps = env.state.episode_steps.clone()
    frame = env.command_terms["reference"].frame.clone()
    env.reset(torch.empty(0, dtype=torch.long), sim_reset_ids=torch.tensor([1]))
    torch.testing.assert_close(env.state.episode_steps, steps)
    torch.testing.assert_close(env.command_terms["reference"].frame, frame)
    torch.testing.assert_close(env.command_terms["reference"].command, torch.tensor(TARGETS)[frame].unsqueeze(-1))
    assert _flat_state(
        env._sim_reads.view(env._term_query_keys[POSITION]), env._sim_reads.view(env._term_query_keys[VELOCITY])
    )[1, :].tolist() == [0.0, 0.0]
    for name, value in retained.items():
        torch.testing.assert_close(env.snapshot_transition(first)[name], value)


def test_truncation_keeps_endpoint_and_resets_episode(dynamo_eager: None) -> None:
    cfg = ToyEnvCfg(goal_frames=3)
    cfg.max_episode_seconds = cfg.ctrl_dt
    env = make_toy(cfg=cfg, num_envs=2)
    env.reset()
    result = env.step(torch.full((2, 1), 0.1))
    assert result.truncated.tolist() == [True, True]
    assert result.terminated.tolist() == [False, False]
    assert env.snapshot_transition(env.state)["done"].tolist() == [True, True]
    assert bool((env.snapshot_transition(env.state)["s1"][:, 0] > 0).all())
    assert env.state.episode_steps.tolist() == [0, 0]
    assert env.command_terms["reference"].frame.tolist() == [0, 0]
    assert result.final_obs is not None
    torch.testing.assert_close(result.obs["goal"], torch.full((2, cfg.goal_frames), TARGETS[0]))
    torch.testing.assert_close(result.final_obs.obs["goal"], torch.full((2, cfg.goal_frames), TARGETS[2]))
    imagined = ImaginedTask(env.cfg.for_imagined(), "cpu")
    torch.testing.assert_close(
        result.final_obs.obs.value,
        imagined.heads.critic_observation(
            imagined.contexts.context(
                torch.full((2,), 2, dtype=torch.long),
                state=env.snapshot_transition(env.state)["s1"],
                action=(env.snapshot_transition(env.state)["s1"]).new_zeros(
                    (*(torch.ones(2, dtype=torch.long)).shape, imagined.heads.action_dim)
                ),
                previous=(env.snapshot_transition(env.state)["s1"]).new_zeros(
                    (*(torch.ones(2, dtype=torch.long)).shape, imagined.heads.action_dim)
                ),
                xi=env.command_terms["reference"].context,
            )
        ),
    )


def test_soft_termination_is_not_the_hard_environment_boundary(env: SuperMimicEnv) -> None:
    env.sim.position.fill_(1.6)
    env._sim_reads.execute()
    task = ImaginedTask(env.cfg.for_imagined(), "cpu")
    action = torch.zeros(3, task.heads.action_dim)
    ctx = task.contexts.context(
        env.command_terms["reference"].frame,
        state=_flat_state(
            env._sim_reads.view(env._term_query_keys[POSITION]), env._sim_reads.view(env._term_query_keys[VELOCITY])
        ),
        action=action,
        previous=action,
        xi=env.command_terms["reference"].context,
    )
    assert bool((task.heads.soft_termination(ctx) > 0.5).all())
    result = env.step(torch.zeros(3, 1))
    assert not bool(result.terminated.any())


def test_engine_errors_distinguish_physics_failure_from_ordinary_done(
    env: SuperMimicEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both failures and ordinary terminations end an episode; engine status lets
    # the collector distinguish failed simulation rows before publication.
    env.sim.position[2].fill_(2.5)
    env._sim_reads.execute()
    physics_step = env.physics_step

    def fail_one_row() -> None:
        physics_step()
        env.engine_error_codes[1] = 7

    monkeypatch.setattr(env, "physics_step", fail_one_row)
    result = env.step(torch.zeros(3, 1))
    snapshot = env.snapshot_transition(result)
    assert snapshot["done"].tolist() == [False, True, True]
    assert env.engine_error_codes.tolist() == [0, 7, 0]
    assert env.engine_error_mask.tolist() == [False, True, False]
    assert result.terminated.tolist() == [False, True, True]
    assert result.episode_steps.tolist() == [1, 0, 0]
    monkeypatch.setattr(env, "physics_step", physics_step)
    next_snapshot = env.snapshot_transition(env.step(torch.zeros(3, 1)))
    assert env.engine_error_codes.tolist() == [0, 0, 0]
    assert not env.engine_error_mask.any()
    assert next_snapshot["done"].tolist() == [False, False, False]
    assert snapshot["done"].tolist() == [False, True, True]


def test_status_buffer_and_control_duration(env: SuperMimicEnv) -> None:
    status = env.engine_error_codes
    status.fill_(7)
    env.step(torch.zeros(3, 1))
    assert env.engine_error_codes is status
    torch.testing.assert_close(status, torch.zeros(3, dtype=torch.int32))
    assert env.cfg.ctrl_dt > 0


def test_compiled_task_heads_preserve_values_and_gradients(dynamo_eager: None) -> None:
    eager, compiled = make_toy_task(), make_toy_task()
    compiled.heads.compile_heads()
    state = torch.randn(3, eager.world_state.size, requires_grad=True)
    action = torch.randn(3, 1, requires_grad=True)
    previous, frame, context = torch.zeros_like(action), torch.arange(3), torch.zeros(3, 0)
    outputs = []
    for task in (eager, compiled):
        torch.manual_seed(0)
        observed = task.contexts.context(frame, state=state, action=previous, previous=previous, xi=context)
        physical = task.contexts.context(frame, state=state, action=action, previous=previous, xi=context)
        critic_ctx = task.contexts.context(frame, state=state, action=previous, previous=previous, xi=context)
        outputs.append(
            (
                task.heads.observation(observed),
                task.heads.reward(physical),
                task.heads.soft_termination(physical),
                task.heads.critic_observation(critic_ctx),
                task.heads.goal(task.contexts.reference_context(frame)),
                task.heads.normalize_context(context),
            )
        )
    for result, reference in zip(outputs[0], outputs[1], strict=True):
        torch.testing.assert_close(result, reference)
    gradients = [
        torch.autograd.grad(
            task.heads.reward(
                task.contexts.context(
                    frame,
                    state=state,
                    action=action,
                    previous=previous,
                    xi=state.new_zeros((*frame.shape, task.world_context.size)),
                )
            ).sum(),
            (state, action),
        )
        for task in (eager, compiled)
    ]
    for result, reference in zip(*gradients, strict=True):
        torch.testing.assert_close(result, reference)


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("MOTRIX_TEST_MANAGER_COMPILE") != "1", reason="opt-in real Inductor runtime")
def test_inductor_manager_schedule_matches_shared_heads() -> None:
    env = make_toy(num_envs=2)
    env.reset()
    for action in (torch.full((2, 1), 0.1), torch.full((2, 1), -0.2)):
        result = env.step(action)
        transition = env.snapshot_transition(env.state)
        imagined = ImaginedTask(env.cfg.for_imagined(), "cpu")
        torch.testing.assert_close(
            result.reward,
            imagined.heads.reward(
                imagined.contexts.context(
                    (transition["f"] + 1) % len(TARGETS),
                    state=transition["s1"],
                    action=transition["a"],
                    previous=transition["a_prev"],
                    xi=transition["s1"].new_zeros(
                        (*((transition["f"] + 1) % len(TARGETS)).shape, imagined.world_context.size)
                    ),
                )
            ),
        )
    previous_frame = env.command_terms["reference"].frame[0].item()
    env.reset(torch.tensor([1]))
    env.step(torch.zeros(2, 1))
    assert env.command_terms["reference"].frame.tolist() == [(previous_frame + 1) % len(TARGETS), 1]


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA simulation")
def test_warp_transition_and_world_context_stay_on_sim_device(tmp_path):
    pytest.importorskip("motrix_env_motrixsim_warp.register")
    scene = tmp_path / "hinge.xml"
    scene.write_text(
        '<mujoco><worldbody><body name="arm"><joint name="joint" type="hinge"/>'
        '<geom type="capsule" fromto="0 0 0 0 0 .3" size=".03"/></body></worldbody>'
        '<actuator><velocity joint="joint" name="joint" kv="1" ctrlrange="-1 1"/></actuator></mujoco>'
    )
    cfg = ToyEnvCfg(world_model_context={"physical": _PhysicalContextCfg()})
    from motrix_env_core.config.scene.base import BodyCfg, SceneObjsCfg
    from motrix_env_core.config.scene.mjcf import MjcfFileCfg

    cfg.scene.objs = SceneObjsCfg(robot=BodyCfg(model=MjcfFileCfg(file=scene), base_link_name="arm"))
    from motrix_env_core.registry import EnvBuildSpec

    env = EnvBuildSpec(SuperMimicEnv, cfg, sim="motrixsim-warp").make(num_envs=2)
    with env.device_context():
        initial = env.reset()
        assert all(group.device == env.device for group in initial.obs.groups.values())
        actions = torch.tensor([[0.25], [-0.25]])
        transition = env.snapshot_transition(env.step(actions))
        assert all(field.device == actions.device for field in transition.values())
        torch.testing.assert_close(transition["a"], actions)
        normalized = env.world_context.normalize(transition["xi"])
        torch.testing.assert_close(
            normalized, (transition["xi"] - actions.new_tensor([1, -2])) / actions.new_tensor([2, 4])
        )
