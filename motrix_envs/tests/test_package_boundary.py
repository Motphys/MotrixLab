# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest

import motrix_env_core
import motrix_envs  # noqa: F401
from motrix_env_core import registry
from motrix_env_core.base import EnvCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_envs.locomotion.wbt.dex_evt import make_dex_evt_wbt_cfg
from motrix_envs.locomotion.wbt.g1.common import make_g1_wbt_cfg
from motrix_envs.locomotion.wbt.g1.dance import make_g129dof_wbt_dance_cfg
from motrix_envs.locomotion.wbt.k1 import make_k1_wbt_cfg


def test_core_registry_discovers_builtin_environments():
    assert registry.contains("cartpole")
    assert registry.contains("g1-wbt-dance")


@pytest.mark.parametrize("make_cfg", [make_g1_wbt_cfg, make_k1_wbt_cfg, make_dex_evt_wbt_cfg])
def test_wbt_robot_config_accepts_motion_files(make_cfg):
    cfg = make_cfg(motion_files=("dance.npz",))

    assert cfg.command_cfgs()["motion"].motion_files == ("dance.npz",)


@pytest.mark.parametrize("make_cfg", [make_g1_wbt_cfg, make_k1_wbt_cfg, make_dex_evt_wbt_cfg])
def test_wbt_robot_config_preserves_list_motion_files(make_cfg):
    cfg = make_cfg(motion_files=("default.npz",))
    # Manager configuration is Python-only; motion sources also accept lists.
    cfg.command_cfgs()["motion"].motion_files = ["dance.yaml.npz"]

    assert cfg.command_cfgs()["motion"].motion_files == ["dance.yaml.npz"]


def test_builtin_and_framework_defaults_are_isolated():
    first_env = EnvCfg()
    second_env = EnvCfg()
    first_scene = SceneCfg()
    second_scene = SceneCfg()
    first_g1 = make_g129dof_wbt_dance_cfg()
    second_g1 = make_g129dof_wbt_dance_cfg()

    second_env_dt = second_env.sim.dt
    second_scene_distance = second_scene.system_camera.distance
    second_scene_obj_count = len(second_scene.objs)
    hip_index = second_g1.scene.objs.robot.key_pose.joint_names.index("left_hip_pitch_joint")
    second_g1_hip_angle = second_g1.scene.objs.robot.key_pose.poses["default"][hip_index]
    second_g1_camera_distance = second_g1.scene.system_camera.distance
    second_g1_obj_count = len(second_g1.scene.objs)
    second_g1_ground_roughness = second_g1.scene.assets.mat_ground.roughness
    second_g1_floor_height = second_g1.scene.objs.floor.height
    second_g1_robot_prefix = second_g1.scene.objs.robot.prefix
    second_motion_files = second_g1.command_cfgs()["motion"].motion_files
    reward_name = next(iter(second_g1.reward_cfgs()))
    second_reward_weight = second_g1.reward_cfgs()[reward_name].weight
    observation_name = next(iter(second_g1.observation_cfgs()["policy"]))
    second_observation_scale = second_g1.observation_cfgs()["policy"][observation_name].scale

    first_env.sim.dt = 0.005
    first_scene.system_camera.distance = 8.0
    first_g1.scene.objs.robot.key_pose.poses["default"][hip_index] = 1.0
    first_g1.scene.system_camera.distance = 9.0
    first_g1.scene.assets.mat_ground.roughness = 0.9
    first_g1.scene.objs.floor.height = 0.5
    first_g1.scene.objs.robot.prefix = "first_"
    first_g1.command_cfgs()["motion"].motion_files = ("first.npz",)
    first_g1.reward_cfgs()[reward_name].weight = second_reward_weight + 1.0
    first_g1.observation_cfgs()["policy"][observation_name].scale = 2.0

    assert second_env.sim.dt == second_env_dt
    assert second_scene.system_camera.distance == second_scene_distance
    assert len(second_scene.objs) == second_scene_obj_count
    assert second_g1.scene.objs.robot.key_pose.poses["default"][hip_index] == second_g1_hip_angle
    assert second_g1.scene.system_camera.distance == second_g1_camera_distance
    assert len(second_g1.scene.objs) == second_g1_obj_count
    assert second_g1.scene.assets.mat_ground.roughness == second_g1_ground_roughness
    assert second_g1.scene.objs.floor.height == second_g1_floor_height
    assert second_g1.scene.objs.robot.prefix == second_g1_robot_prefix
    assert second_g1.command_cfgs()["motion"].motion_files == second_motion_files
    assert second_g1.reward_cfgs()[reward_name].weight == second_reward_weight
    assert second_g1.observation_cfgs()["policy"][observation_name].scale == second_observation_scale

    assert first_env.sim is not second_env.sim
    assert first_scene.system_camera is not second_scene.system_camera
    assert first_scene.objs is not second_scene.objs
    assert first_g1.command_cfgs()["motion"] is not second_g1.command_cfgs()["motion"]
    assert first_g1.reward_cfgs()[reward_name] is not second_g1.reward_cfgs()[reward_name]
    assert (
        first_g1.observation_cfgs()["policy"][observation_name]
        is not second_g1.observation_cfgs()["policy"][observation_name]
    )
    assert first_g1.scene is not second_g1.scene
    assert first_g1.scene.system_camera is not second_g1.scene.system_camera
    assert first_g1.scene.assets is not second_g1.scene.assets
    assert first_g1.scene.assets.mat_ground is not second_g1.scene.assets.mat_ground
    assert first_g1.scene.objs is not second_g1.scene.objs
    assert first_g1.scene.objs.floor is not second_g1.scene.objs.floor
    assert first_g1.scene.objs.robot is not second_g1.scene.objs.robot
    assert first_g1.scene.objs.robot.key_pose is not second_g1.scene.objs.robot.key_pose


def test_core_facade_reexports_framework_public_api():
    import motrix_envs.core as facade

    assert facade.__all__ == motrix_env_core.__all__
    for name in motrix_env_core.__all__:
        assert getattr(facade, name) is getattr(motrix_env_core, name)
