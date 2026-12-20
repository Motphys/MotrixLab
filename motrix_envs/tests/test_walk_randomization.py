# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for humanoid-walk reset-time dynamics randomization."""

import numpy as np
import pytest
import torch

from motrix_env_core.manager import ManagerEnv
from motrix_envs.locomotion.humanoid.g1 import make_g129dof_walk_flat_cfg
from motrix_envs.locomotion.humanoid.mdp.randomization import WalkRandomizationCfg


def test_walk_randomization_cfg_rejects_invalid_ranges():
    with pytest.raises(ValueError, match="kp_scale_range"):
        WalkRandomizationCfg(kp_scale_range=(1.1, 0.9))
    with pytest.raises(ValueError, match="sliding_friction_range"):
        WalkRandomizationCfg(sliding_friction_range=(0.0, 1.25))
    with pytest.raises(ValueError, match="base_com_offset_noise"):
        WalkRandomizationCfg(base_com_offset_noise=(0.05, -0.05, 0.05))
    with pytest.raises(ValueError, match="base_mass_offset_range"):
        WalkRandomizationCfg(base_mass_offset_range=(3.0, -1.0))


def test_walk_env_randomized_reset_samples_within_ranges():
    cfg = make_g129dof_walk_flat_cfg()
    env = ManagerEnv(cfg, num_envs=2)
    try:
        env.initialize()
        names = (
            "randomize_kp",
            "randomize_damping",
            "randomize_friction",
            "randomize_link_mass",
            "randomize_base_mass",
            "randomize_base_com",
        )
        events = {name: cfg.event_cfgs()[name] for name in names}
        nominal = {name: event.params["nominal"].resolve(env._model, context="test") for name, event in events.items()}
        program = env._reset_manager.program
        before = {name: program.buffer(f"{name}.params['output']").clone() for name in names}
        env.step(torch.zeros((2, env.num_actuators), dtype=torch.float32))
        for key, value in before.items():
            torch.testing.assert_close(program.buffer(f"{key}.params['output']"), value, rtol=0, atol=0)
        env.reset(torch.tensor([1], dtype=torch.long))
        for name in ("randomize_kp", "randomize_damping", "randomize_friction", "randomize_link_mass"):
            default = nominal[name]
            interval = events[name].params["scale_range" if name == "randomize_friction" else "ranges"]
            values = program.buffer(f"{name}.params['output']")
            assert bool((values >= default * interval[0] - 1e-6).all())
            assert bool((values <= default * interval[1] + 1e-6).all())
        mass = program.buffer("randomize_base_mass.params['output']")
        interval = events["randomize_base_mass"].params["offset_range"]
        assert bool((mass >= nominal["randomize_base_mass"] + interval[0]).all())
        assert bool((mass <= nominal["randomize_base_mass"] + interval[1]).all())
        com = program.buffer("randomize_base_com.params['output']")
        noise = events["randomize_base_com"].params["amplitude"]
        assert bool(((com - nominal["randomize_base_com"]).abs() <= noise).all())
        walk = env.command_terms["walk"]
        # Phase increments invert the configured gait-period interval.
        command_cfg = cfg.command_cfgs()["walk"]
        min_period = max(command_cfg.gait_period - command_cfg.gait_period_randomization_width, 0.1)
        max_period = max(command_cfg.gait_period + command_cfg.gait_period_randomization_width, 0.1)
        min_phase_step = 2.0 * np.pi * cfg.ctrl_dt / max_period
        max_phase_step = 2.0 * np.pi * cfg.ctrl_dt / min_period
        assert bool((walk.phase_step.numpy() >= min_phase_step - 1e-6).all())
        assert bool((walk.phase_step.numpy() <= max_phase_step + 1e-6).all())
    finally:
        del env


def test_randomization_uses_nominal_and_compact_rows_without_accumulation() -> None:
    from motrix_env_core.manager.context import ManagerContext
    from motrix_env_core.manager.random import RandomSource
    from motrix_env_core.mdp.randomization import randomize_parameter

    ctx = ManagerContext(
        env_id=torch.arange(8),
        actions={},
        commands={},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(8, dtype=torch.bool),
        terminated=torch.zeros(8, dtype=torch.bool),
        truncated=torch.zeros(8, dtype=torch.bool),
        sim_failed=torch.zeros(8, dtype=torch.bool),
        episode_steps=torch.zeros(8, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        rand=RandomSource(),
        reward=torch.zeros(8),
    )
    nominal = torch.tensor([2.0, 4.0])
    output = torch.full((2, 2), -100.0)
    ids = torch.tensor([7, 2])
    for _ in range(3):
        randomize_parameter(ctx, ids, nominal=nominal, ranges=(1.1, 1.2), output=output)
        assert bool((output >= nominal * 1.1).all())
        assert bool((output <= nominal * 1.2).all())
    torch.testing.assert_close(nominal, torch.tensor([2.0, 4.0]))


def test_degenerate_randomization_ranges_do_not_declare_parameter_writes() -> None:
    from motrix_robots.unitree import UnitreeG129Dof

    from motrix_envs.locomotion.humanoid.cfg import make_walk_events_cfg

    events = make_walk_events_cfg(
        UnitreeG129Dof(),
        randomization=WalkRandomizationCfg(
            enabled=True,
            kp_scale_range=(2.0, 2.0),
            damping_scale_range=(3.0, 3.0),
            sliding_friction_range=(2.0, 2.0),
            link_mass_scale_range=(2.0, 2.0),
            base_mass_offset_range=(2.0, 2.0),
        ),
    )
    # Equal bounds mean disabled, not a constant override, even away from identity.
    assert set(events) == {"humanoid_state"}
    assert len(events["humanoid_state"].params["writes"]) == 6


@pytest.mark.parametrize("rough", [False, True])
def test_spawn_uses_highest_nine_point_height_on_compact_rows(rough: bool) -> None:
    from motrix_env_core.manager.context import ManagerContext
    from motrix_env_core.manager.random import RandomSource
    from motrix_env_core.sim.terrain import HeightFieldGrid
    from motrix_envs.locomotion.humanoid.mdp.reset import reset_walk_state

    ctx = ManagerContext(
        env_id=torch.arange(8),
        actions={},
        commands={},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(8, dtype=torch.bool),
        terminated=torch.zeros(8, dtype=torch.bool),
        truncated=torch.zeros(8, dtype=torch.bool),
        sim_failed=torch.zeros(8, dtype=torch.bool),
        episode_steps=torch.zeros(8, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        rand=RandomSource(),
        reward=torch.zeros(8),
    )
    # This grid is the analytic plane h(x,y)=x+y. The highest 3x3 sample is
    # h(x+0.15,y+0.15), not the centre sample, so omitting the footprint fails.
    grid = HeightFieldGrid(
        heights=torch.tensor([[-20.0, 0.0], [0.0, 20.0]], dtype=torch.float64),
        origin=torch.tensor([-10.0, -10.0], dtype=torch.float64),
        spacing=torch.tensor([20.0, 20.0], dtype=torch.float64),
        z0=torch.zeros(1, dtype=torch.float64),
        constant=2.0,
        enabled=rough,
    )
    writes = {
        "position": torch.empty(2, 3),
        "rotation": torch.empty(2, 4),
        "linear_velocity": torch.empty(2, 3),
        "angular_velocity": torch.empty(2, 3),
        "joints_position": torch.empty(2, 2),
        "joints_velocity": torch.empty(2, 2),
    }
    initial = torch.tensor([0.0, 0.0, 1.0])
    quaternion = torch.tensor([0.0, 0.0, 0.0, 1.0])
    joints = torch.tensor([0.2, -0.3])
    reset_walk_state(
        ctx,
        torch.tensor([7, 2]),
        initial_position=initial,
        initial_quaternion=quaternion,
        default_joint_position=joints,
        heightfield=grid,
        spawn_xy_range=0.5,
        writes=writes,
    )
    position = writes["position"]
    expected = 1.0 + position[:, 0] + position[:, 1] + 0.3 if rough else torch.full((2,), 3.0)
    torch.testing.assert_close(position[:, 2], expected)
    torch.testing.assert_close(writes["rotation"], quaternion.expand(2, -1))
    torch.testing.assert_close(writes["joints_position"], joints.expand(2, -1))
    torch.testing.assert_close(writes["joints_velocity"], torch.zeros(2, 2))
