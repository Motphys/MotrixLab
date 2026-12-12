# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Behavioral contract tests for the manager-based quadruped navigation family."""

import math

import pytest
import torch
from motrix_robots.quadruped import QuadrupedRobotCfg

from motrix_env_core import registry
from motrix_env_core.manager import ManagerEnv
from motrix_env_core.sim.selection.link import RootLinkSelector
from motrix_envs.locomotion.quadruped.navigation.cfg import QuadrupedNavigationEnvCfg


@pytest.mark.parametrize("axis", [0, 1])
def test_navigation_tilt_termination_distinguishes_upright_boundary_and_inverted(axis: int) -> None:
    from motrix_envs.locomotion.quadruped.navigation.mdp.terminations import tilted_termination

    # Genuine unit xyzw rotations around roll/pitch exercise both sides of the
    # 75-degree boundary. Inversion must not alias the upright gravity direction.
    angles = torch.deg2rad(torch.tensor([0.0, 74.999, 75.001, 180.0], dtype=torch.float64))
    rotations = torch.zeros(4, 4, dtype=torch.float64)
    rotations[:, axis] = torch.sin(angles / 2)
    rotations[:, 3] = torch.cos(angles / 2)
    actual = tilted_termination(None, rotations, math.radians(75))
    torch.testing.assert_close(actual, torch.tensor([False, False, True, True]))


@pytest.mark.parametrize(
    ("env_name", "action_dim"),
    [
        ("anymalc-navigation-flat", 12),
        ("go2-navigation-flat", 12),
    ],
)
def test_navigation_presets_use_shared_manager_env(env_name, action_dim):
    env = registry.make(env_name, num_envs=2)
    env.initialize()

    assert type(env) is ManagerEnv
    assert isinstance(env.cfg, QuadrupedNavigationEnvCfg)
    assert isinstance(env.cfg.scene.objs.robot, QuadrupedRobotCfg)
    assert env.action_space.shape == (action_dim,)
    # Fixed part: lin/ang velocity (3+3), projected gravity (3), command (3),
    # navigation state (5); robot part: joint pos/vel + action echo (3 × A).
    assert env.state.obs.policy.shape == (2, 17 + 3 * action_dim)


@pytest.mark.parametrize("signal", ["position", "velocity"])
def test_go2_joint_observation_matches_simulated_state(signal: str) -> None:
    from motrix_env_core.manager.resolver import ManagerTermResolver
    from motrix_env_core.sim import BodyJointPositionQuery, BodyJointVelocityQuery
    from motrix_env_core.sim.selection.body import BodySelector

    env = registry.make("go2-navigation-flat", num_envs=2)
    env.initialize()
    env.step(torch.full((2, 12), 0.25))
    body = BodySelector(entity="robot")
    if signal == "position":
        cfg = env.cfg.observations["policy"].terms["joint_pos"]
        query = BodyJointPositionQuery(selection=body)
    else:
        cfg = env.cfg.observations["policy"].terms["joint_vel"]
        query = BodyJointVelocityQuery(selection=body)
    reference = env.sim.compile_reads({"joint": query})
    reference.execute()
    expected = reference["joint"]
    if signal == "position":
        defaults = cfg.params["defaults"].resolve(env._model, context="test")
        expected = expected - defaults.to(expected.dtype)
    resolver = ManagerTermResolver(env._term_query_keys, sim_model_params=env._resolved_sim_model_params)
    call = resolver.resolve_observation("policy", "joint", cfg(env._build_context()))
    observed = call.invoke(env._torch_executor.ctx, sim_states=env._sim_reads)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def test_navigation_reset_samples_target_relative_to_spawn():
    env = registry.make("anymalc-navigation-flat", num_envs=4, mode="train")
    env.initialize()
    env.reset(torch.arange(4))

    navigation = env.command_terms["navigation"]
    offset_low, offset_high = navigation.offset_low, navigation.offset_high
    offsets = navigation.target[:, :2] - navigation.spawn_xy
    assert bool((offsets >= offset_low - 1e-4).all())
    assert bool((offsets <= offset_high + 1e-4).all())
    yaws = navigation.target[:, 2]
    assert bool((yaws >= -math.pi).all()) and bool((yaws <= math.pi).all())
    # The reset term places each base at its lane's sampled spawn position.
    base_xy = env._sim_reads[env._term_query_keys[RootLinkSelector(entity="robot").position]][:, :2]
    assert torch.allclose(base_xy, navigation.spawn_xy, atol=1e-4)


@pytest.mark.parametrize("episode_ids", [[], [2, 0]])
def test_navigation_sim_only_reset_preserves_episode_progress(episode_ids: list[int]) -> None:
    env = registry.make("go2-navigation-flat", num_envs=4, mode="train")
    env.initialize()
    navigation = env.command_terms["navigation"]
    # Keep the target outside the sampling range to distinguish a new episode
    # from a continued episode without depending on a particular RNG sequence.
    navigation.target.fill_(100.0)
    navigation.ever_reached.fill_(1.0)
    navigation.min_distance.fill_(0.01)
    navigation.arrival.fill_(1.0)
    navigation.approach.fill_(0.5)
    before = {
        name: getattr(navigation, name).clone()
        for name in ("target", "spawn_xy", "ever_reached", "min_distance", "arrival", "approach")
    }

    env.reset(torch.tensor(episode_ids, dtype=torch.long), sim_reset_ids=torch.tensor([1]))

    assert torch.equal(navigation.target[1], before["target"][1])
    assert navigation.ever_reached[1] == before["ever_reached"][1]
    assert navigation.min_distance[1] == before["min_distance"][1]
    assert navigation.arrival[1] == 0.0
    assert navigation.approach[1] == 0.0
    assert torch.allclose(
        env._sim_reads[env._term_query_keys[RootLinkSelector(entity="robot").position]][1, :2],
        navigation.spawn_xy[1],
        atol=1e-4,
    )
    error = navigation.target[1, :2] - navigation.spawn_xy[1]
    assert torch.allclose(navigation.position_error[1], error)
    assert torch.allclose(navigation.distance[1], torch.linalg.vector_norm(error))
    for row in episode_ids:
        assert not torch.equal(navigation.target[row], before["target"][row])
        assert navigation.ever_reached[row] == 0.0
        assert navigation.min_distance[row] == navigation.distance[row]
        assert navigation.arrival[row] == 0.0
        assert navigation.approach[row] == 0.0
    # An unselected lane must not change even in a mixed reset pass.
    for name, value in before.items():
        assert torch.equal(getattr(navigation, name)[3], value[3])


def test_navigation_step_publishes_navigation_metrics():
    env = registry.make("anymalc-navigation-flat", num_envs=2, mode="train")
    env.initialize()
    env.reset(torch.arange(2))

    state = env.step(torch.zeros((2, 12)))
    assert "target_distance" in state.metrics
    assert "target_reached" in state.metrics
    distance = state.metrics["target_distance"].flatten()
    assert bool((distance > 0).all())


def test_navigation_heading_arrows_follow_robot_each_step():
    env = registry.make("anymalc-navigation-flat", num_envs=2, mode="play")
    env.initialize()
    env.reset(torch.arange(2))
    # The step event runs pre-physics against the previous read snapshot.
    root_before = env._sim_reads[env._term_query_keys[RootLinkSelector(entity="robot").position]].clone()
    navigation = env.command_terms["navigation"]

    env.step(torch.zeros((2, 12)))

    buffers = {
        f"params['writes'][{name!r}]": env._prephysics_writes.buffer(
            f"events['heading_arrows'].params['writes'][{name!r}]"
        )
        for name in ("robot_pos", "desired_pos", "robot_rot", "desired_rot")
    }
    robot_pos = buffers["params['writes']['robot_pos']"][:, 0]
    desired_pos = buffers["params['writes']['desired_pos']"][:, 0]
    assert torch.allclose(robot_pos[:, :2], root_before[:, :2], atol=1e-5)
    assert torch.allclose(desired_pos[:, :2], root_before[:, :2], atol=1e-5)
    assert torch.allclose(robot_pos[:, 2], torch.full((2,), 0.76), atol=1e-6)
    # The freshly reset base is at rest, so the actual-heading arrow falls
    # back to the base heading: the default reset orientation has yaw zero.
    assert torch.allclose(
        buffers["params['writes']['robot_rot']"][:, 0],
        torch.tensor((0.0, 0.0, 0.0, 1.0)).expand(2, 4),
        atol=1e-6,
    )
    # The desired-heading arrow points along the commanded direction: the
    # per-axis-clamped position error, matching the p-controller command.
    desired_xy = torch.clamp(navigation.position_error, -1.0, 1.0)
    expected_yaw = torch.atan2(desired_xy[:, 1], desired_xy[:, 0])
    desired_rot = buffers["params['writes']['desired_rot']"][:, 0]
    yaw = 2.0 * torch.atan2(desired_rot[:, 2], desired_rot[:, 3])
    wrapped = (yaw - expected_yaw + math.pi) % (2.0 * math.pi) - math.pi
    assert bool((wrapped.abs() < 1e-4).all())


def test_navigation_heading_arrows_align_when_reached():
    env = registry.make("anymalc-navigation-flat", num_envs=2, mode="play")
    env.initialize()
    env.reset(torch.arange(2))
    navigation = env.command_terms["navigation"]
    # Force the reached state: commanded velocity is zero, so both arrows rest
    # on the base heading and must agree.
    navigation.position_error.zero_()
    navigation.reached.fill_(1.0)

    env.step(torch.zeros((2, 12)))

    buffers = {
        f"params['writes'][{name!r}]": env._prephysics_writes.buffer(
            f"events['heading_arrows'].params['writes'][{name!r}]"
        )
        for name in ("robot_pos", "desired_pos", "robot_rot", "desired_rot")
    }
    robot_rot = buffers["params['writes']['robot_rot']"][:, 0]
    desired_rot = buffers["params['writes']['desired_rot']"][:, 0]
    assert torch.allclose(robot_rot, desired_rot, atol=1e-6)


def test_navigation_heading_arrows_are_play_only():
    # Training pays nothing for visualization; for_play adds heading arrows
    # alongside the same reset event, with their inputs declared by the event.
    env = registry.make("anymalc-navigation-flat", num_envs=2, mode="train")
    env.initialize()

    assert set(env.cfg.event_cfgs()) == {"robot_state"}
    play_cfg = env.cfg.for_play()
    assert set(play_cfg.event_cfgs()) == {"robot_state", "heading_arrows"}
    assert play_cfg.events["robot_state"] == env.cfg.events["robot_state"]
    assert play_cfg is not env.cfg
    assert play_cfg.events is not env.cfg.events
    assert play_cfg.events["robot_state"] is not env.cfg.events["robot_state"]
    assert play_cfg.commands["navigation"] is not env.cfg.commands["navigation"]
    assert set(env.cfg.event_cfgs()) == {"robot_state"}
    event = play_cfg.events["heading_arrows"](env._build_context())
    assert event.kwargs["base_lin_vel"] == RootLinkSelector(entity="robot").linear_velocity
