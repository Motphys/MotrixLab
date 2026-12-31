# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Walk reward/state contracts; full simulator rollouts are integration tests."""

import numpy as np
import pytest
import torch

from motrix_env_core import registry
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.env import ManagerBasedEnv
from motrix_env_core.manager.kernel_data import validate_kernel_data
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.mdp.randomization import randomize_parameter, randomize_parameter_offset
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import RootLinkSelector
from motrix_env_core.sim.terrain import HeightFieldGrid
from motrix_envs.locomotion.quadruped.walk.go2 import make_go2_control_cfg, make_go2_walk_flat_cfg
from motrix_envs.locomotion.quadruped.walk.mdp import events, rewards
from motrix_envs.locomotion.quadruped.walk.mdp.command import FootState, QuadrupedWalkCommand, bootstrap_foot_history


@pytest.fixture
def walk_context() -> tuple[ManagerContext, QuadrupedWalkCommand, FootState]:
    # Use the actual command/state factories, not a partial fake environment.
    cfg = registry.make_env_config("go2-walk-flat")
    build = BuildContext(cfg=cfg, actions={}, commands={}, num_envs=4, seed=7)
    velocity = validate_kernel_data(cfg.commands["velocity"](build), context="walk test velocity")
    feet = velocity.feet
    velocity.sim.update(
        {
            **{f"position_{i}": torch.zeros(4, 3) for i in range(4)},
            **{f"contact_{i}": torch.zeros(4, 2) for i in range(4)},
            "world_positions": torch.zeros(4, 4, 3),
            "joint_velocity": torch.zeros_like(feet.last_joint_vel),
        }
    )
    ctx = RLManagerContext(
        env_id=torch.arange(4),
        actions={},
        commands={"velocity": velocity},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(4, 1, dtype=torch.bool),
        terminated=torch.zeros(4, dtype=torch.bool),
        truncated=torch.zeros(4, dtype=torch.bool),
        sim_failed=torch.zeros(4, dtype=torch.bool),
        episode_steps=torch.zeros(4, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        rand=RandomSource(),
        reward=torch.zeros(4),
    )
    velocity.command.zero_()
    velocity.swing_fraction.fill_(0.5)
    return ctx, velocity, feet


def _flat_ground(height: float = 0.0) -> HeightFieldGrid:
    return HeightFieldGrid(
        heights=torch.zeros(2, 2, dtype=torch.float64),
        origin=torch.zeros(2, dtype=torch.float64),
        spacing=torch.ones(2, dtype=torch.float64),
        z0=torch.zeros(1, dtype=torch.float64),
        constant=height,
        enabled=False,
    )


def test_base_height_penalty_is_terrain_relative(walk_context) -> None:
    ctx, _, _ = walk_context
    positions = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, 0.6], [0.0, 0.0, 0.4], [0.0, 0.0, 0.5]])
    torch.testing.assert_close(
        rewards.base_height_reward(ctx, positions, _flat_ground(0.2), target=0.3),
        torch.tensor([0.0, 0.01, 0.01, 0.0]),
        atol=1e-7,
        rtol=1e-5,
    )
    # Translating both terrain and root must not change the reward.
    positions[:, 2] += 1.0
    torch.testing.assert_close(
        rewards.base_height_reward(ctx, positions, _flat_ground(1.2), target=0.3),
        torch.tensor([0.0, 0.01, 0.01, 0.0]),
        atol=1e-7,
        rtol=1e-5,
    )


def test_tracking_velocity_uses_forward_reverse_and_lateral_sigmas(walk_context) -> None:
    ctx, velocity, _ = walk_context
    velocity.command.copy_(torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, 0.5, 0.0]]))
    result = rewards.tracking_lin_vel_reward(ctx, torch.zeros(4, 3), sigma=0.5, forward_sigma=0.25, lateral_sigma=0.125)
    torch.testing.assert_close(result, torch.exp(torch.tensor([-4.0, -2.0, -2.0, -6.0])))
    # Perfect tracking remains one, including combined axes.
    torch.testing.assert_close(
        rewards.tracking_lin_vel_reward(ctx, velocity.command, sigma=0.5, forward_sigma=0.25, lateral_sigma=0.125),
        torch.ones(4),
    )


def test_hip_deadband_is_symmetric_and_ignores_other_joints(walk_context) -> None:
    ctx, _, feet = walk_context
    default = torch.zeros(feet.last_joint_vel.shape[1])
    position = default.expand(4, -1).clone()
    hips = torch.tensor([0, 3, 6, 9])
    position[0, hips] = 0.125
    position[1, hips] = -0.125
    position[2, hips] = 0.375
    position[3, 1] = 10.0
    penalty = rewards.hip_position_reward(ctx, position, default, hips, tolerance=0.125, sigma=0.25)
    torch.testing.assert_close(penalty, torch.tensor([0.0, 0.0, 1.0, 0.0]))
    position[2, hips] *= -1
    torch.testing.assert_close(rewards.hip_position_reward(ctx, position, default, hips, 0.125, 0.25), penalty)


@pytest.mark.parametrize(("reduction", "expected"), [("max", 4.0), ("sum", 5.0)])
def test_dof_acc_uses_velocity_difference_and_control_period(walk_context, reduction: str, expected: float) -> None:
    ctx, _, feet = walk_context
    feet.last_joint_vel.fill_(3.0)
    joint_vel = feet.last_joint_vel.clone()
    joint_vel[:, 0] += ctx.dt
    joint_vel[:, 1] -= 2 * ctx.dt
    torch.testing.assert_close(rewards.dof_acc_reward(ctx, joint_vel, reduction), torch.full((4,), expected))
    ctx.dt *= 2
    torch.testing.assert_close(rewards.dof_acc_reward(ctx, joint_vel, reduction), torch.full((4,), expected / 4))


def _swing_height(ctx: ManagerContext, *, sinusoidal: bool = False, penalty: bool = False) -> torch.Tensor:
    return rewards.swing_feet_z_reward(
        ctx,
        standing_threshold=0.05,
        base_height_target=0.3,
        foot_height_reference_offset=0.02,
        target_foot_height=0.1,
        height_sigma=0.025,
        penalty=penalty,
        sinusoidal=sinusoidal,
        rise_fraction=0.2,
        plateau_fraction=0.3,
    )


def test_swing_height_requires_swing_and_airborne_feet(walk_context) -> None:
    ctx, velocity, feet = walk_context
    velocity.feet_phase.fill_(0.75)
    feet.feet_pos[:, :, 2] = -0.22  # Ground reference -.32 plus target height .1.
    feet.feet_contact[1] = True
    velocity.feet_phase[2] = 0.25
    feet.feet_pos[3, :, 2] -= 0.05
    result = _swing_height(ctx)
    torch.testing.assert_close(result[:3], torch.tensor([1.0, 0.0, 0.0]))
    assert 0 < result[3] < result[0]


def test_swing_height_lift_plateau_and_place_profile(walk_context) -> None:
    ctx, velocity, feet = walk_context
    # Start, plateau and end each have a different physical target.
    velocity.feet_phase.copy_(torch.tensor([0.5, 0.675, 1.0, 1.0])[:, None].expand(-1, 4))
    feet.feet_pos[:, :, 2] = torch.tensor([-0.32, -0.22, -0.32, -0.22])[:, None]
    result = _swing_height(ctx, sinusoidal=True)
    torch.testing.assert_close(result[:3], torch.ones(3))
    assert result[3] < result[2]


def test_swing_height_penalty_is_world_frame_and_moving_only(walk_context) -> None:
    ctx, velocity, feet = walk_context
    velocity.feet_phase.fill_(0.75)
    velocity.command[0, 0] = 0.5
    velocity.command[1, 2] = 0.5  # Yaw-only commands do not trigger this recipe.
    velocity.command[3, 0] = 0.5
    feet.feet_world_pos[:, :, 2] = 0.2
    velocity.feet_phase[3] = 0.25
    torch.testing.assert_close(_swing_height(ctx, penalty=True), torch.tensor([0.04, 0.0, 0.0, 0.0]))


def test_touchdown_penalizes_only_low_descending_feet(walk_context) -> None:
    ctx, _, feet = walk_context
    feet.last_feet_pos[:, :, 2] = torch.tensor([-0.3, -0.3, -0.1, -0.3])[:, None]
    feet.feet_pos[:, :, 2] = torch.tensor([-0.31, -0.301, -0.11, -0.29])[:, None]
    result = rewards.touchdown_velocity_reward(ctx, 0.04, 0.3, 0.02, speed_sigma=1.0, speed_clip=3.0)
    assert result[0] > result[1] > 0
    torch.testing.assert_close(result[2:], torch.zeros(2))


def test_contact_agreement_and_drag_phase_weight(walk_context) -> None:
    ctx, velocity, feet = walk_context
    velocity.feet_phase.fill_(0.75)
    feet.feet_contact[1:] = True
    velocity.feet_phase[2] = 0.5  # Lift boundary has zero drag weight.
    velocity.feet_phase[3] = 0.25
    torch.testing.assert_close(rewards.contact_reward(ctx), torch.tensor([1.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(rewards.swing_contact_reward(ctx, 0.05, True, 1.0), torch.tensor([0.0, 2.0, 0.0, 0.0]))
    torch.testing.assert_close(rewards.swing_contact_reward(ctx, 0.05, False, 1.0), torch.tensor([0.0, 1.0, 1.0, 0.0]))


def test_stance_motion_excludes_first_contact_and_scales_only_forward(walk_context) -> None:
    ctx, velocity, feet = walk_context
    velocity.feet_phase.zero_()
    velocity.command.copy_(torch.tensor([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.0]]))
    feet.feet_contact.fill_(True)
    feet.last_feet_contact.fill_(True)
    feet.feet_world_pos[:, :, 0] = 0.001
    result = rewards.swing_contact_reward(ctx, 0.05, True, 1.5)
    torch.testing.assert_close(result, 0.3 * torch.tensor([1.0, 1.25, 1.5, 1.0]))
    feet.last_feet_contact.zero_()
    torch.testing.assert_close(rewards.swing_contact_reward(ctx, 0.05, True, 1.5), torch.zeros(4))


def test_static_anchor_latches_releases_and_penalizes_accumulated_drift(walk_context) -> None:
    ctx, velocity, feet = walk_context
    feet.fresh.zero_()
    feet.last_feet_contact.fill_(True)
    for i in range(4):
        velocity.sim[f"contact_{i}"].fill_(10.0)
    velocity.update(ctx)
    assert feet.anchor_valid.all()
    torch.testing.assert_close(rewards.swing_contact_reward(ctx, 0.05, True, 1.0), torch.zeros(4))
    velocity.sim["world_positions"][:, :, 0] += 0.006
    velocity.update(ctx)
    feet.last_feet_world_pos.copy_(feet.feet_world_pos)  # No one-tick velocity contribution.
    small = rewards.swing_contact_reward(ctx, 0.05, True, 1.0)
    torch.testing.assert_close(small, torch.full((4,), 0.8))
    # Reward evaluation must not latch or release history itself.
    anchor = feet.anchor_pos.clone()
    rewards.swing_contact_reward(ctx, 0.05, True, 1.0)
    torch.testing.assert_close(feet.anchor_pos, anchor)
    velocity.sim["world_positions"][:, :, 0] += 0.054
    velocity.update(ctx)
    feet.last_feet_world_pos.copy_(feet.feet_world_pos)
    large = rewards.swing_contact_reward(ctx, 0.05, True, 1.0)
    assert ((large > small) & (large < 4.0)).all()
    velocity.command[0, 0] = 0.5
    velocity.sim["contact_0"][1].zero_()
    velocity.update(ctx)
    assert not feet.anchor_valid[0].any()
    assert not feet.anchor_valid[1, 0]
    assert feet.anchor_valid[1, 1:].all()


def test_feet_spacing_penalizes_both_pairs_without_signed_cancellation(walk_context) -> None:
    ctx, _, feet = walk_context
    feet.feet_pos[:, :, 1] = torch.tensor(
        [
            [0.15, -0.15, 0.15, -0.15],
            [0.2, -0.2, 0.15, -0.15],
            [0.15, -0.15, 0.2, -0.2],
            [0.2, -0.2, 0.1, -0.1],
        ]
    )
    result = rewards.feet_spacing_reward(ctx, default_feet_width=torch.full((2,), 0.3), tolerance=0.01, sigma=0.05)
    torch.testing.assert_close(result[0], torch.tensor(1.0))
    torch.testing.assert_close(result[1], result[2])
    assert result[3] < result[1] < result[0]


def test_posture_gate_softens_lateral_yaw_but_not_reverse(walk_context) -> None:
    ctx, velocity, feet = walk_context
    velocity.command.copy_(torch.tensor([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.3]]))
    result = rewards.feet_spacing_reward(ctx, default_feet_width=torch.zeros(2), tolerance=0.01, sigma=0.05)
    torch.testing.assert_close(result[:2], torch.ones(2))
    torch.testing.assert_close(result[2:], torch.full((2,), 0.7))


def test_feet_slip_uses_full_xyz_velocity_and_current_contact(walk_context) -> None:
    ctx, _, feet = walk_context
    feet.last_feet_world_pos.fill_(7.0)
    feet.feet_world_pos.copy_(feet.last_feet_world_pos)
    feet.feet_world_pos[:, 0] += ctx.dt * torch.tensor([1.0, 2.0, 3.0])
    feet.feet_world_pos[:, 1] += 100.0  # Airborne motion must not contribute.
    feet.feet_contact[:, 0] = True
    torch.testing.assert_close(rewards.feet_slip_reward(ctx), torch.full((4,), 14.0), atol=1e-4, rtol=1e-5)
    ctx.dt *= 2
    torch.testing.assert_close(rewards.feet_slip_reward(ctx), torch.full((4,), 3.5), atol=1e-4, rtol=1e-5)


def test_torque_penalty_uses_supplied_native_force(walk_context) -> None:
    ctx, _, _ = walk_context
    force = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 3.0], [-1.0, 2.0, -3.0], [2.0, -4.0, 6.0]])
    original = force.clone()
    torch.testing.assert_close(rewards.torques_reward(ctx, force), torch.tensor([0.0, 14.0, 14.0, 56.0]))
    torch.testing.assert_close(force, original)


def test_foot_history_partial_reset_bootstraps_only_original_rows(walk_context) -> None:
    ctx, velocity, feet = walk_context
    feet.fresh.zero_()
    feet.last_feet_pos.fill_(9.0)
    feet.last_feet_world_pos.fill_(8.0)
    feet.last_joint_vel.fill_(7.0)
    feet.last_feet_contact.fill_(True)
    feet.anchor_valid.fill_(True)
    selected = torch.tensor([3, 1])  # Noncontiguous, reordered original row IDs.
    velocity.sim["world_positions"].copy_(torch.arange(4.0)[:, None, None].expand(-1, 4, 3))
    velocity.sim["joint_velocity"].copy_(torch.arange(4.0)[:, None].expand_as(feet.last_joint_vel))
    for i in range(4):
        velocity.sim[f"position_{i}"].copy_(torch.arange(4.0)[:, None].expand(-1, 3))
    velocity.reset(ctx, selected, torch.tensor([True, False]))
    bootstrap_foot_history(ctx, ctx.env_id)
    torch.testing.assert_close(feet.last_joint_vel[selected], velocity.sim["joint_velocity"][selected])
    torch.testing.assert_close(feet.last_feet_world_pos[selected], velocity.sim["world_positions"][selected])
    torch.testing.assert_close(feet.last_feet_pos[selected, 0], velocity.sim["position_0"][selected])
    torch.testing.assert_close(feet.last_joint_vel[[0, 2]], torch.full_like(feet.last_joint_vel[[0, 2]], 7.0))
    torch.testing.assert_close(feet.last_feet_world_pos[[0, 2]], torch.full((2, 4, 3), 8.0))
    assert not feet.anchor_valid[selected].any()
    assert feet.anchor_valid[[0, 2]].all()
    assert not feet.last_feet_contact[selected].any()
    assert feet.last_feet_contact[[0, 2]].all()


def test_reset_writes_compact_rows_with_bounded_noise_and_terrain_clearance(walk_context) -> None:
    ctx, _, _ = walk_context
    torch.manual_seed(19)
    selected = torch.tensor([3, 1])
    writes = {
        "position": torch.empty(2, 3),
        "rotation": torch.empty(2, 4),
        "linear_velocity": torch.empty(2, 3),
        "angular_velocity": torch.empty(2, 3),
        "joints_position": torch.empty(2, 3),
        "joints_velocity": torch.empty(2, 3),
    }
    default = torch.tensor([0.5, -0.5, 0.0])
    params = dict(
        initial_position=torch.tensor([0.0, 0.0, 0.4]),
        initial_quaternion=torch.tensor([1.0, 0.0, 0.0, 0.0]),
        default_joint_position=default,
        joint_limits=torch.tensor([[-2.0, 2.0]]).expand(3, -1),
        heightfield=_flat_ground(0.2),
        footprint=torch.tensor([[-0.25, -0.15], [0.25, 0.15]]),
        spawn_xy_range=0.3,
        joint_pos_scale_range=(0.8, 1.2),
        joint_pos_noise=0.01,
        joint_vel_noise=0.2,
        base_lin_vel_noise=torch.tensor([0.1, 0.2, 0.3]),
        base_ang_vel_noise=torch.tensor([0.3, 0.2, 0.1]),
        writes=writes,
    )
    events.reset_walk_state(ctx, selected, **params)
    low = torch.minimum(default * 0.8, default * 1.2) - 0.01
    high = torch.maximum(default * 0.8, default * 1.2) + 0.01
    assert ((writes["joints_position"] >= low) & (writes["joints_position"] <= high)).all()
    assert (writes["joints_velocity"].abs() <= 0.2).all()
    assert (writes["linear_velocity"].abs() <= params["base_lin_vel_noise"]).all()
    assert (writes["angular_velocity"].abs() <= params["base_ang_vel_noise"]).all()
    assert (writes["position"][:, :2].abs() <= 0.3).all()
    torch.testing.assert_close(writes["position"][:, 2], torch.full((2,), 0.6))
    assert not torch.equal(writes["joints_position"][0], writes["joints_position"][1])
    # Deterministic reset is the same function with neutral bindings, not a second path.
    params.update(
        spawn_xy_range=0.0,
        joint_pos_scale_range=(1.0, 1.0),
        joint_pos_noise=0.0,
        joint_vel_noise=0.0,
        base_lin_vel_noise=torch.zeros(3),
        base_ang_vel_noise=torch.zeros(3),
    )
    events.reset_walk_state(ctx, selected, **params)
    torch.testing.assert_close(writes["joints_position"], default.expand(2, -1))
    torch.testing.assert_close(writes["joints_velocity"], torch.zeros(2, 3))
    torch.testing.assert_close(writes["linear_velocity"], torch.zeros(2, 3))
    torch.testing.assert_close(writes["angular_velocity"], torch.zeros(2, 3))
    torch.testing.assert_close(writes["position"], params["initial_position"].expand(2, -1))


def test_dynamics_randomizers_fill_compact_rows_without_mutating_nominals(walk_context) -> None:
    ctx, _, _ = walk_context
    torch.manual_seed(11)
    selected = torch.tensor([3, 1])
    nominal = torch.tensor([10.0, 20.0, 30.0])
    output = torch.empty(2, 3)
    randomize_parameter(ctx, selected, nominal=nominal, ranges=(0.8, 1.2), output=output)
    assert ((output / nominal >= 0.8) & (output / nominal <= 1.2)).all()
    assert not torch.equal(output[0], output[1])
    torch.testing.assert_close(nominal, torch.tensor([10.0, 20.0, 30.0]))
    friction = torch.tensor([0.5, 0.02, 0.03])
    ground = torch.empty(2, 1, 3)
    events.randomize_walk_friction(
        ctx, selected, nominal=friction, friction_range=(0.4, 0.9), high_traction_sampling=False, output=ground
    )
    assert ((ground[:, 0, 0] >= 0.4) & (ground[:, 0, 0] <= 0.9)).all()
    torch.testing.assert_close(ground[:, 0, 1:], friction[1:].expand(2, -1))
    mass = torch.empty(2, 1)
    events.randomize_walk_base_mass(
        ctx, selected, nominal=torch.tensor([5.0]), scale_range=(0.8, 1.2), offset_range=(-0.1, 0.1), output=mass
    )
    assert ((mass >= 3.9) & (mass <= 6.1)).all()
    com = torch.empty(2, 1, 3)
    center = torch.tensor([[0.1, 0.2, 0.3]])
    noise = torch.tensor([0.01, 0.02, 0.03])
    randomize_parameter_offset(ctx, selected, nominal=center, amplitude=noise, output=com)
    assert ((com - center).abs() <= noise).all()
    torch.testing.assert_close(center, torch.tensor([[0.1, 0.2, 0.3]]))


def test_high_traction_sampling_biases_same_draw_upward(walk_context) -> None:
    ctx, _, _ = walk_context
    nominal = torch.tensor([0.5, 0.02, 0.03])
    uniform, biased = torch.empty(2, 1, 3), torch.empty(2, 1, 3)
    for output, high_traction in ((uniform, False), (biased, True)):
        torch.manual_seed(3)
        events.randomize_walk_friction(
            ctx,
            torch.tensor([3, 1]),
            nominal=nominal,
            friction_range=(0.4, 0.9),
            high_traction_sampling=high_traction,
            output=output,
        )
    assert (biased[:, 0, 0] > uniform[:, 0, 0]).all()
    torch.testing.assert_close(biased[:, 0, 1:], uniform[:, 0, 1:])


def test_push_overwrites_xy_and_clears_vertical_velocity(walk_context) -> None:
    ctx, _, _ = walk_context
    output = torch.full((2, 1, 3), 100.0)
    events.push_world_velocity(ctx, torch.tensor([3, 1]), velocity_xy=0.2, output=output)
    assert (output[..., :2].abs() <= 0.2).all()
    torch.testing.assert_close(output[..., 2], torch.zeros(2, 1))


def _native_dynamics(env: ManagerBasedRLEnv) -> tuple[np.ndarray, ...]:
    # Effective overrides have no backend-neutral read API. Read the engine only
    # at this integration boundary; do not infer them from nominal model facts.
    model, data = env.sim._model, env.sim._data
    base = model.get_link(env.cfg.scene.objs.robot.resolved_base_link_name)
    return (
        np.column_stack([np.asarray(a.get_kp_override(data)).reshape(-1) for a in model.actuators]),
        np.column_stack([np.asarray(a.get_kd_override(data)).reshape(-1) for a in model.actuators]),
        np.asarray(model.get_geom("floor").get_friction_override(data)).copy(),
        np.asarray(base.get_mass_override(data)).reshape(-1).copy(),
        np.asarray(base.get_center_of_mass_override(data)).reshape(env.num_envs, 3).copy(),
    )


@pytest.mark.integration
def test_go2_control_matches_policy_playback_with_external_commands() -> None:
    cfg = make_go2_walk_flat_cfg().for_play()
    cfg.commands["velocity"].velocity.standing_probability = 1.0
    playback = ManagerBasedRLEnv(cfg)
    control = ManagerBasedEnv(make_go2_control_cfg())
    obs = control.reset()
    torch.testing.assert_close(obs.policy, playback.reset().obs.policy)
    torch.testing.assert_close(obs["target"], torch.zeros_like(obs["target"]))

    action = torch.linspace(-0.1, 0.1, control.action_space.shape[0]).unsqueeze(0)
    target = torch.tensor([[0.4, -0.1, 0.2]])
    for env in (playback, control):
        env.command_terms["velocity"].command.copy_(target)
    for _ in range(3):
        obs = control.step(action)
        torch.testing.assert_close(obs["target"], target)
        torch.testing.assert_close(obs.policy, playback.step(action).obs.policy)


@pytest.mark.integration
def test_randomization_is_episode_constant_and_partial_reset_preserves_other_rows() -> None:
    env = registry.make("go2-walk-rough", num_envs=4, mode="train")
    env.reset()
    before = _native_dynamics(env)
    assert np.unique(before[0], axis=0).shape[0] > 1
    assert np.unique(before[3]).size > 1
    env.step(torch.zeros((env.num_envs, *env.action_space.shape)))
    for actual, expected in zip(_native_dynamics(env), before, strict=True):
        np.testing.assert_array_equal(actual, expected)
    env.reset(torch.tensor([3, 1]))
    after = _native_dynamics(env)
    for index, (actual, expected) in enumerate(zip(after, before, strict=True)):
        np.testing.assert_array_equal(actual[[0, 2]], expected[[0, 2]])
        if index in (0, 1, 3):  # Only gains and base mass are randomized by this task.
            assert not np.array_equal(actual[[3, 1]], expected[[3, 1]])
        else:
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.integration
@pytest.mark.parametrize(
    "env_name", [f"{robot}-walk-{terrain}" for robot in ("go1", "go2", "anymalc") for terrain in ("flat", "rough")]
)
def test_walk_presets_roll_out_finite_manager_transitions(env_name: str) -> None:
    env = registry.make(env_name, num_envs=2, mode="train")
    env.reset()
    # A reset position is absolute, not a translation added to the asset's root pose.
    # Disable XY spawn here so the declared root position can be compared directly.
    params = dict(env.cfg.events["reset_state"].params)
    cfg = registry.make_env_config(env_name).for_play()
    cfg.events["reset_state"].params["spawn_xy_range"] = 0.0
    reset_env = ManagerBasedRLEnv(cfg, num_envs=2)
    reset_env.reset()
    probe = reset_env.sim.compile_reads({"position": RootLinkSelector().position})
    probe.execute()
    torch.testing.assert_close(probe["position"], params["initial_position"].expand(2, -1))
    for _ in range(3):
        state = env.step(torch.zeros((env.num_envs, *env.action_space.shape)))
        assert state.reward.shape == (2,)
        assert torch.isfinite(state.reward).all()
        assert set(state.reward_terms) == set(env.cfg.rewards)
        for value in state.reward_terms.values():
            assert torch.isfinite(value).all()


@pytest.mark.integration
@pytest.mark.parametrize("terrain", ["flat", "rough"])
def test_go1_action_and_joint_observations_share_native_order(terrain: str) -> None:
    cfg = registry.make_env_config(f"go1-walk-{terrain}").for_play()
    joint_names = tuple(
        f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf")
    )
    joints = JointSelector(names=joint_names)
    cfg.events["reset_state"].params["spawn_xy_range"] = 0.0
    env = ManagerBasedRLEnv(cfg, num_envs=1)
    env.reset()
    writes = env.sim.compile_writes({"q": joints.write.position, "dq": joints.write.velocity})
    q = torch.tensor([[0.01, 0.81, -1.81, 0.02, 0.82, -1.82, 0.03, 0.83, -1.83, 0.04, 0.84, -1.84]])
    dq = torch.arange(12, dtype=torch.float32).reshape(1, 12) * 0.1
    writes.buffer("q").copy_(q)
    writes.buffer("dq").copy_(dq)
    writes.execute()
    state = env.step(torch.zeros((1, 12)))
    probe = env.sim.compile_reads({"q": joints.position, "dq": joints.velocity})
    probe.execute()
    default = torch.tensor(cfg.scene.objs.robot.key_pose.poses["default"])
    torch.testing.assert_close(state.obs.policy[:, 6:18], probe["q"] - default)
    torch.testing.assert_close(
        state.obs.policy[:, 18:30], probe["dq"] * cfg.observations["policy"].terms["joint_velocity"].scale
    )
    targets = torch.tensor([[0.12, 0.82, -1.82, 0.13, 0.83, -1.83, 0.14, 0.84, -1.84, 0.15, 0.85, -1.85]])
    action = (targets - default) / cfg.actions["joints"].action_scale
    env.step(action)
    controls = env.sim.compile_reads({"ctrl": cfg.actions["joints"].actuators.ctrl})
    controls.execute()
    torch.testing.assert_close(controls["ctrl"], targets)
    actuator_joints = tuple(declaration.joint_name for declaration in cfg.scene.objs.robot.actuators.values())
    assert actuator_joints == joint_names
