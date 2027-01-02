# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Numerical command lifecycle contracts without a simulator backend."""

import torch

from motrix_env_core.base import EnvCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.kernel_data import validate_kernel_data
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_envs.locomotion.quadruped.walk.mdp.command import (
    FootTrackingCfg,
    QuadrupedWalkCommand,
    QuadrupedWalkCommandCfg,
    VelocityCommandCfg,
    bootstrap_foot_history,
)


def _config(
    velocity: VelocityCommandCfg = VelocityCommandCfg(),
    *,
    gait_schedule_enabled: bool = False,
    gait_schedule_smoothing_time_s: float = 0.6,
) -> QuadrupedWalkCommandCfg:
    return QuadrupedWalkCommandCfg(
        feet=FootTrackingCfg(
            contacts=tuple(SensorSelector(names=(f"contact_{i}",)).values for i in range(4)),
            feet_positions=tuple(SensorSelector(names=(f"position_{i}",)).values for i in range(4)),
            world_positions=GeomSelector(names=("feet",)).position,
            joint_velocity=JointSelector(names=("joint",)).velocity,
        ),
        velocity=velocity,
        gait_schedule_enabled=gait_schedule_enabled,
        gait_schedule_smoothing_time_s=gait_schedule_smoothing_time_s,
    )


def _build(cfg: QuadrupedWalkCommandCfg, count: int = 4) -> tuple[QuadrupedWalkCommand, ManagerContext]:
    build = BuildContext(cfg=EnvCfg(), actions={}, commands={}, num_envs=count, seed=3)
    term = validate_kernel_data(cfg(build), context="test command")
    term.sim.update(
        {
            **{f"position_{i}": torch.zeros(count, 3) for i in range(4)},
            **{f"contact_{i}": torch.zeros(count, 2) for i in range(4)},
            "world_positions": torch.zeros(count, 4, 3),
            "joint_velocity": torch.zeros(count, cfg.feet.num_joints),
        }
    )
    ctx = RLManagerContext(
        env_id=torch.arange(count),
        actions={},
        commands={"velocity": term},
        metrics={},
        dt=0.1,
        sim_reset_requested=torch.zeros((count, 1), dtype=torch.bool),
        terminated=torch.zeros(count, dtype=torch.bool),
        truncated=torch.zeros(count, dtype=torch.bool),
        sim_failed=torch.zeros(count, dtype=torch.bool),
        episode_steps=torch.zeros(count, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        rand=RandomSource(),
        reward=torch.zeros(count),
    )
    term.reset(ctx, torch.arange(count), torch.ones(count, dtype=torch.bool))
    term.update(ctx)  # ManagerBasedRLEnv initialization callback.
    return term, ctx


def _step(term: QuadrupedWalkCommand, ctx: ManagerContext) -> None:
    bootstrap_foot_history(ctx, ctx.env_id)
    term.update(ctx)
    term.advance(ctx)


def test_tracking_configuration_allocates_selected_joint_width_per_runtime() -> None:
    cfg = _config()
    cfg.feet.num_joints = 6
    first, _ = _build(cfg)
    second, _ = _build(cfg)
    assert first.feet.last_joint_vel.shape == (4, 6)
    first.feet.last_joint_vel.fill_(2.0)
    torch.testing.assert_close(second.feet.last_joint_vel, torch.zeros(4, 6))


def test_initialization_reset_and_transition_phase() -> None:
    term, ctx = _build(_config())
    assert torch.count_nonzero(term.feet_phase) == 0
    assert term.control_steps == 0
    assert torch.isinf(term.remaining).all()
    command = term.command.clone()
    _step(term, ctx)
    torch.testing.assert_close(term.command, command)
    torch.testing.assert_close(term.phase, torch.full((4,), 0.2))
    expected = term.feet_phase.clone()
    term.reset(ctx, torch.tensor([3, 1]), torch.tensor([True, False]))
    assert torch.count_nonzero(term.feet_phase[[3, 1]]) == 0
    torch.testing.assert_close(term.feet_phase[[0, 2]], expected[[0, 2]])
    _step(term, ctx)
    torch.testing.assert_close(term.phase[[3, 1]], torch.full((2,), 0.2))
    assert term.control_steps == 2


def test_reinitialize_does_not_advance_phase_timer_or_curriculum() -> None:
    term, ctx = _build(_config(velocity=VelocityCommandCfg(resampling_seconds_range=(0.5, 0.5))))
    _step(term, ctx)
    term.reset(ctx, ctx.env_id, torch.ones(4, dtype=torch.bool))
    term.update(ctx)  # Repeated ManagerBasedRLEnv.reset, without a step event.
    assert torch.count_nonzero(term.feet_phase) == 0
    assert torch.count_nonzero(term.phase) == 0
    torch.testing.assert_close(term.remaining, torch.full((4,), 0.5))
    assert term.control_steps == 1
    _step(term, ctx)
    torch.testing.assert_close(term.phase, torch.full((4,), 0.2))
    torch.testing.assert_close(term.remaining, torch.full((4,), 0.4))
    assert term.control_steps == 2


def test_standing_freezes_hidden_clock_and_resumes() -> None:
    term, ctx = _build(_config())
    _step(term, ctx)
    term.command.zero_()
    hidden = term.phase.clone()
    _step(term, ctx)
    torch.testing.assert_close(term.phase, hidden)
    torch.testing.assert_close(term.feet_phase, term.foot_offsets.expand(4, -1))
    term.command[:, 0] = 0.5
    _step(term, ctx)
    torch.testing.assert_close(term.phase, hidden + 0.2)


def test_curriculum_uses_global_control_steps_before_resampling() -> None:
    velocity = VelocityCommandCfg(
        lower=(-1.0, -1.0, -1.0),
        upper=(1.0, 1.0, 1.0),
        hard_cases=((0.7, 0.2, 0.1),),
        hard_case_curriculum=((0, 0.0), (2, 1.0)),
        hard_case_curriculum_steps_per_iteration=1,
        resampling_seconds_range=(0.1, 0.1),
    )
    term, ctx = _build(_config(velocity=velocity))
    _step(term, ctx)
    torch.testing.assert_close(term.hard_case_probability, torch.tensor(0.5))
    term.reset(ctx, torch.tensor([2]), torch.tensor([True]))
    _step(term, ctx)
    torch.testing.assert_close(term.hard_case_probability, torch.tensor(1.0))
    torch.testing.assert_close(term.command, torch.tensor(velocity.hard_cases).expand(4, -1))
    torch.testing.assert_close(term.remaining, torch.full((4,), 0.1))


def test_standing_wins_over_hard_cases_and_persists_across_resamples() -> None:
    velocity = VelocityCommandCfg(
        lower=(-1.0, -1.0, -1.0),
        upper=(1.0, 1.0, 1.0),
        standing_probability=1.0,
        hard_cases=((0.7, 0.2, 0.1),),
        hard_case_probability=1.0,
        standing_episode=True,
        resampling_seconds_range=(0.1, 0.1),
    )
    term, ctx = _build(_config(velocity=velocity))
    for _ in range(3):
        _step(term, ctx)
        assert torch.count_nonzero(term.command) == 0
        assert term.standing_episode.all()


def test_schedule_slews_and_new_timer_does_not_carry_overshoot() -> None:
    term, ctx = _build(
        _config(
            velocity=VelocityCommandCfg(
                lower=(1.0, 0.0, 0.0), upper=(1.0, 0.0, 0.0), resampling_seconds_range=(0.15, 0.15)
            ),
            gait_schedule_enabled=True,
            gait_schedule_smoothing_time_s=1.0,
        )
    )
    _step(term, ctx)
    torch.testing.assert_close(term.gait_schedule_alpha, torch.full((4,), 0.1))
    torch.testing.assert_close(term.remaining, torch.full((4,), 0.05))
    _step(term, ctx)
    torch.testing.assert_close(term.gait_schedule_alpha, torch.full((4,), 0.2))
    torch.testing.assert_close(term.remaining, torch.full((4,), 0.15))


def test_reset_rows_bootstrap_before_physics_then_advance_after_evaluation() -> None:
    term, ctx = _build(_config())
    feet = term.feet
    feet.last_feet_pos.fill_(7.0)
    feet.last_feet_world_pos.fill_(8.0)
    feet.last_joint_vel.fill_(9.0)
    feet.last_feet_contact.fill_(True)
    feet.anchor_valid.fill_(True)
    selected = torch.tensor([3, 1])
    term.reset(ctx, selected, torch.tensor([True, False]))
    for index in range(4):
        term.sim[f"position_{index}"].fill_(2.0)
    term.sim["world_positions"].fill_(3.0)
    term.sim["joint_velocity"].fill_(4.0)
    bootstrap_foot_history(ctx, ctx.env_id)
    torch.testing.assert_close(feet.last_feet_pos[selected], torch.full((2, 4, 3), 2.0))
    torch.testing.assert_close(feet.last_feet_world_pos[selected], torch.full((2, 4, 3), 3.0))
    torch.testing.assert_close(feet.last_joint_vel[selected], torch.full((2, 12), 4.0))
    torch.testing.assert_close(feet.last_feet_pos[[0, 2]], torch.full((2, 4, 3), 7.0))
    assert not feet.last_feet_contact[selected].any()
    assert feet.last_feet_contact[[0, 2]].all()
    assert not feet.anchor_valid[selected].any()
    for index in range(4):
        term.sim[f"position_{index}"].fill_(5.0)
    term.sim["world_positions"].fill_(6.0)
    term.sim["joint_velocity"].fill_(10.0)
    term.update(ctx)
    torch.testing.assert_close(feet.feet_pos, torch.full((4, 4, 3), 5.0))
    torch.testing.assert_close(feet.last_feet_pos[selected], torch.full((2, 4, 3), 2.0))
    torch.testing.assert_close(feet.last_joint_vel[selected], torch.full((2, 12), 4.0))
    term.advance(ctx)
    torch.testing.assert_close(feet.last_feet_pos, feet.feet_pos)
    torch.testing.assert_close(feet.last_feet_world_pos, feet.feet_world_pos)
    torch.testing.assert_close(feet.last_joint_vel, torch.full((4, 12), 10.0))


def test_anchors_latch_confirmed_stance_and_release_on_motion_or_liftoff() -> None:
    term, ctx = _build(_config())
    term.command.zero_()
    feet = term.feet
    for index in range(4):
        term.sim[f"contact_{index}"][:, 0] = 1.0
    term.sim["world_positions"].fill_(2.0)
    term.update(ctx)
    assert not feet.anchor_valid.any()
    term.advance(ctx)
    term.update(ctx)
    assert feet.anchor_valid.all()
    term.sim["world_positions"].fill_(3.0)
    term.update(ctx)
    torch.testing.assert_close(feet.anchor_pos, torch.full((4, 4, 2), 2.0))
    term.command[0, 0] = 1.0
    term.sim["contact_0"][1, 0] = 0.0
    term.update(ctx)
    assert not feet.anchor_valid[0].any()
    assert not feet.anchor_valid[1, 0]
    assert feet.anchor_valid[1, 1:].all()


def test_update_preserves_action_reference_until_advance_resamples() -> None:
    velocity = VelocityCommandCfg(
        lower=(0.7, 0.0, 0.0),
        upper=(0.7, 0.0, 0.0),
        resampling_seconds_range=(0.1, 0.1),
    )
    term, ctx = _build(_config(velocity=velocity))
    term.command[:, 0] = 0.2
    before = term.feet_phase.clone()
    bootstrap_foot_history(ctx, ctx.env_id)
    term.update(ctx)
    # Rewards run here: the reference still matches the action's starting observation.
    torch.testing.assert_close(term.command[:, 0], torch.full((4,), 0.2))
    torch.testing.assert_close(term.feet_phase, before)
    assert term.control_steps == 0
    term.advance(ctx)
    torch.testing.assert_close(term.command[:, 0], torch.full((4,), 0.7))
    torch.testing.assert_close(term.phase, torch.full((4,), 0.2))
    assert term.control_steps == 1
    term.update(ctx)
    assert term.control_steps == 1
