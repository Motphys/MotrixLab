# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Behavioral contract tests for the manager-based humanoid walk presets."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from motrix_env_core import registry
from motrix_env_core.config.scene import ProceduralHFieldAssetCfg
from motrix_env_core.manager import ManagerEnv
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.env import _collect_model_queries
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.sim.model import GeomFrictionQuery, TerrainHeightQuery
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.terrain import heightfield_lookup
from motrix_envs.locomotion.humanoid.cfg import (
    HumanoidVelocityTrackingManagerEnvCfg,
    make_humanoid_walk_cfg,
    make_walk_events_cfg,
)
from motrix_envs.locomotion.humanoid.dex_evt import (
    make_dex_evt_walk_flat_cfg,
    make_dex_evt_walk_rough_cfg,
)
from motrix_envs.locomotion.humanoid.g1 import (
    make_g129dof_walk_flat_cfg,
    make_g129dof_walk_rough_cfg,
)
from motrix_envs.locomotion.humanoid.k1 import (
    make_k1_walk_flat_cfg,
    make_k1_walk_rough_cfg,
)
from motrix_envs.locomotion.humanoid.mdp.command import WalkCommandCfg
from motrix_envs.locomotion.humanoid.microduck import (
    make_microduck_walk_flat_cfg,
    make_microduck_walk_rough_cfg,
)


def test_walk_command_resamples_and_resets_only_selected_rows():
    cfg = WalkCommandCfg(stand_prob=0.0, resampling_time=0.04, gait_period_randomization_width=0.1)
    build = BuildContext(None, {}, {}, None, num_envs=3, seed=0)
    command = cfg(build)
    command.command.fill_(7)
    command.steps[:, 0] = torch.tensor([1.0, 0.0, 0.0])
    torch.manual_seed(0)
    rand = RandomSource()
    command.advance(SimpleNamespace(rand=rand))
    torch.testing.assert_close(command.command[1:], torch.full((2, 3), 7.0))
    assert bool((command.command[0] >= command.vel_limit_low).all())
    assert bool((command.command[0] < command.vel_limit_high).all())
    before_command = command.command.clone()
    before_offsets = command.phase_offset.clone()
    before_steps = command.phase_step.clone()
    command.reset(SimpleNamespace(rand=rand, dt=cfg.ctrl_dt), torch.tensor([1]), torch.tensor([False]))
    torch.testing.assert_close(command.command[[0, 2]], before_command[[0, 2]])
    torch.testing.assert_close(command.phase_offset[[0, 2]], before_offsets[[0, 2]])
    torch.testing.assert_close(command.phase_step[[0, 2]], before_steps[[0, 2]])
    assert bool((command.command[1] >= command.vel_limit_low).all())
    assert bool((command.command[1] < command.vel_limit_high).all())
    assert command.steps[1, 0] == 0


@pytest.mark.parametrize(
    ("env_name", "action_dim", "policy_dim", "value_dim"),
    [
        ("g1-walk-flat", 29, 100, 103),
        ("g1-walk-rough", 29, 100, 103),
        ("dex-evt-walk-rough", 23, 82, 85),
        ("k1-walk-rough", 22, 79, 82),
        ("microduck-walk-rough", 14, 55, 58),
        ("dex-evt-walk-flat", 23, 82, 85),
        ("k1-walk-flat", 22, 79, 82),
        ("microduck-walk-flat", 14, 55, 58),
    ],
)
def test_walk_presets_use_shared_manager_env(env_name, action_dim, policy_dim, value_dim):
    env = registry.make(env_name, num_envs=2)
    env.initialize()
    state = env.state

    assert type(env) is ManagerEnv
    assert isinstance(env.cfg, HumanoidVelocityTrackingManagerEnvCfg)
    assert env.action_space.shape == (action_dim,)
    assert state.obs.policy.shape == (2, policy_dim)
    assert state.obs.value.shape == (2, value_dim)


@pytest.mark.parametrize(
    ("make_flat_cfg", "make_rough_cfg"),
    [
        (make_g129dof_walk_flat_cfg, make_g129dof_walk_rough_cfg),
        (make_dex_evt_walk_flat_cfg, make_dex_evt_walk_rough_cfg),
        (make_k1_walk_flat_cfg, make_k1_walk_rough_cfg),
        (make_microduck_walk_flat_cfg, make_microduck_walk_rough_cfg),
    ],
)
def test_walk_rough_only_overrides_scene_spawn_range_and_render_spacing(make_flat_cfg, make_rough_cfg):
    flat_cfg = make_flat_cfg()
    rough_cfg = make_rough_cfg()

    flat_rewards = flat_cfg.reward_cfgs()
    rough_rewards = rough_cfg.reward_cfgs()
    flat_feet = flat_rewards.pop("feet_phase")
    rough_feet = rough_rewards.pop("feet_phase")
    assert rough_rewards == flat_rewards
    assert rough_feet.func is flat_feet.func
    assert rough_feet.weight == flat_feet.weight
    flat_params, rough_params = dict(flat_feet.params), dict(rough_feet.params)
    flat_grid = flat_params.pop("heightfield")
    rough_grid = rough_params.pop("heightfield")
    assert flat_params == rough_params
    assert isinstance(flat_grid, TerrainHeightQuery)
    assert flat_grid == rough_grid
    flat_events = flat_cfg.event_cfgs()
    rough_events = rough_cfg.event_cfgs()
    flat_state = flat_events.pop("humanoid_state")
    rough_state = rough_events.pop("humanoid_state")
    # Terrain variation must not drop or retune the flat preset dynamics events.
    assert rough_events.keys() == flat_events.keys()
    for name, flat_event in flat_events.items():
        rough_event = rough_events[name]
        assert rough_event.func is flat_event.func
        assert rough_event.mode == flat_event.mode
        assert rough_event.params.keys() == flat_event.params.keys()
        for key, flat_value in flat_event.params.items():
            rough_value = rough_event.params[key]
            if isinstance(flat_value, torch.Tensor):
                torch.testing.assert_close(rough_value, flat_value)
            else:
                assert rough_value == flat_value
    flat_state_params, rough_state_params = dict(flat_state.params), dict(rough_state.params)
    flat_spawn = flat_state_params.pop("spawn_xy_range")
    rough_spawn = rough_state_params.pop("spawn_xy_range")
    assert flat_state.func is rough_state.func
    assert flat_state.mode == rough_state.mode
    assert flat_state_params == rough_state_params
    assert rough_cfg.command_cfgs() == flat_cfg.command_cfgs()
    assert rough_cfg.action_cfgs() == flat_cfg.action_cfgs()
    assert rough_cfg.termination_cfgs() == flat_cfg.termination_cfgs()
    assert rough_cfg.sim == flat_cfg.sim
    assert flat_spawn == 0.0
    assert rough_spawn > flat_spawn
    assert flat_cfg.render_spacing > 0.0
    assert rough_cfg.render_spacing == 0.0
    assert isinstance(rough_cfg.scene.assets.terrain, ProceduralHFieldAssetCfg)


def test_walk_explicit_scene_targets_bind_termination_rewards_and_reset() -> None:
    preset = make_g129dof_walk_flat_cfg()
    robot = preset.scene.objs.robot
    cfg = make_humanoid_walk_cfg(
        robot,
        scene=preset.scene,
        termination_geoms=("torso", "head"),
        sole_sites=("left_sole", "right_sole"),
        pose_weights={name: 1.0 for name in robot.key_pose.joint_names},
        ground_geom="terrain",
    )
    term = cfg.termination_cfgs()["colliding"](BuildContext(None, {}, {}, None, num_envs=3, seed=0))
    assert term.kwargs["colliding"].selection.pairs == (("torso", "terrain"), ("head", "terrain"))
    colliding = torch.tensor([[False, False], [True, False], [False, True]])
    torch.testing.assert_close(term.dispatch(None, colliding=colliding), torch.tensor([False, True, True]))
    from motrix_envs.locomotion.humanoid.mdp.randomization import WalkRandomizationCfg

    cfg.events = make_walk_events_cfg(
        cfg.scene.objs.robot,
        ground_geom="terrain",
        randomization=WalkRandomizationCfg(enabled=True, sliding_friction_range=(0.5, 1.5)),
    )
    feet_params = cfg.reward_cfgs()["feet_phase"].params
    assert feet_params["sole_l"].selection.names == ("left_sole",)
    assert feet_params["sole_r"].selection.names == ("right_sole",)
    queries = _collect_model_queries(cfg, {})
    assert TerrainHeightQuery(selection=GeomSelector(entity=None, names="terrain")) in queries
    assert GeomFrictionQuery(selection=GeomSelector(entity=None, names="terrain")) in queries
    assert (
        cfg.reward_cfgs()["feet_phase"].params["heightfield"].selection.names
        == cfg.event_cfgs()["humanoid_state"].params["heightfield"].selection.names
        == "terrain"
    )


def test_humanoid_walk_rejects_incomplete_joint_preset():
    cfg = make_g129dof_walk_flat_cfg()
    cfg.scene.objs.robot.key_pose.joint_names.pop(0)
    cfg.scene.objs.robot.key_pose.poses["default"].pop(0)

    # The backend rejects incomplete key poses at model compile time.
    with pytest.raises(ValueError, match="must cover every joint"):
        ManagerEnv(cfg, num_envs=2)


@pytest.mark.integration
def test_pose_reward_aligns_named_weights_with_default_and_live_joint_positions() -> None:
    from motrix_env_core.manager.resolver import ManagerTermResolver
    from motrix_envs.locomotion.humanoid.mdp.rewards import make_pose_reward_cfg

    cfg = make_g129dof_walk_flat_cfg()
    weights_input = cfg.reward_cfgs()["pose"].params["pose_weights"]
    names = tuple(reversed(dict(weights_input.values)))
    weights = {name: float(index + 1) for index, name in enumerate(names)}
    cfg.reward_cfgs()["pose"].params["pose_weights"] = replace(weights_input, values=weights)
    env = ManagerEnv(cfg, num_envs=2, backend="motrixsim", headless=True)
    env.initialize()
    term = cfg.reward_cfgs()["pose"](env._build_context())
    call = ManagerTermResolver(env._term_query_keys, sim_model_params=env._resolved_sim_model_params).resolve_reward(
        "pose", 0, term
    )
    defaults = term.kwargs["default_joint_angles"].resolve(env._model, context="test pose")
    joint_names = term.kwargs["joint_pos"].selection.resolve(env._model.entity_map, context="test pose")
    position = env._sim_reads[env._term_query_keys[term.kwargs["joint_pos"]]]
    position.copy_(defaults + torch.linspace(0.01, 0.1, len(joint_names)))
    expected = torch.zeros(2)
    for index, name in enumerate(joint_names):
        expected += (position[:, index] - defaults[index]).square() * weights[name]
    expected *= env._manager_context.commands["walk"].penalty_scale
    torch.testing.assert_close(
        call.invoke(env._manager_context, sim_states=env._compiled_manager_program.sim_states), expected
    )
    assert (
        call.kwargs["default_joint_angles"].value.shape
        == call.kwargs["pose_weights"].value.shape
        == (len(joint_names),)
    )

    with pytest.raises(ValueError, match="non-negative"):
        make_pose_reward_cfg(weight=-1.0, pose_weights={names[0]: -1.0})


@pytest.mark.parametrize(
    "env_name", ["g1-walk-flat", "g1-walk-rough", "dex-evt-walk-rough", "k1-walk-rough", "microduck-walk-rough"]
)
def test_walk_reset_preserves_initial_pose_and_terrain_clearance(env_name):
    env = registry.make(env_name, num_envs=4)
    env.initialize()
    params = env.cfg.event_cfgs()["humanoid_state"].params
    heightfield = params["heightfield"].resolve(env._model, context="test reset")
    initial_position = params["initial_position"].resolve(env._model, context="test reset")
    env.reset(torch.arange(4))
    # Read through the same public root query used by observations.
    from motrix_env_core.sim.selection.link import RootLinkSelector

    reads = env.sim.compile_reads({"position": RootLinkSelector("robot").position})
    reads.execute()
    position = reads["position"]
    if params["spawn_xy_range"]:
        assert bool((position[:, :2].abs() <= params["spawn_xy_range"]).all())
        assert torch.unique(position[:, :2], dim=0).shape[0] > 1
        ground = heightfield_lookup(heightfield, position[:, 0].double(), position[:, 1].double())
        assert bool((position[:, 2].double() - ground >= initial_position[2] - 1e-6).all())
    else:
        torch.testing.assert_close(position, initial_position.expand_as(position))
    assert len(env._reset_manager.writes["humanoid_state"]) == 6


def test_walk_randomization_model_queries_compile_declared_targets() -> None:
    from unittest.mock import Mock

    from motrix_env_core.sim.entity_map import SceneEntityMap
    from motrix_env_core.sim.model import SimModelCompiler

    cfg = make_g129dof_walk_flat_cfg()
    query = cfg.event_cfgs()["randomize_base_mass"].params["nominal"]
    compiler = Mock(spec=SimModelCompiler)
    compiler.entity_map = SceneEntityMap()
    query.compile_with(compiler)
    root = cfg.scene.objs.robot.resolved_base_link_name
    compiler.compile_link_mass.assert_called_once_with((root,))
