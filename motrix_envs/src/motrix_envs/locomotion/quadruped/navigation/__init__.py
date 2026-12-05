# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Generic manager-based quadruped navigation task family and robot presets."""

from motrix_robots.anymal import AnymalC
from motrix_robots.unitree import UnitreeGo1Robot

from motrix_env_core import registry
from motrix_env_core.config.scene import SceneObjsCfg
from motrix_env_core.manager import ManagerEnv
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_envs.locomotion.quadruped.navigation.cfg import (
    NavigationActionsCfg,
    NavigationSceneCfg,
    QuadrupedNavigationEnvCfg,
)


def _make_navigation_cfg(robot, *, action_scale: float, max_episode_seconds: float) -> QuadrupedNavigationEnvCfg:
    return QuadrupedNavigationEnvCfg(
        scene=NavigationSceneCfg(objs=SceneObjsCfg(robot=robot)),
        actions=NavigationActionsCfg(joint_position=JointPositionActionCfg(action_scale=action_scale)),
        max_episode_seconds=max_episode_seconds,
    )


@registry.envcfg("anymal_c_navigation_flat")
def make_anymal_c_navigation_flat_cfg() -> QuadrupedNavigationEnvCfg:
    """Navigate ANYmal-C toward a target on flat ground.

    zh_CN: 控制 ANYmal-C 在平地上朝目标位置导航。
    """
    return _make_navigation_cfg(AnymalC(), action_scale=0.06, max_episode_seconds=7.0)


@registry.envcfg("go1-navigation-flat")
def make_go1_navigation_flat_cfg() -> QuadrupedNavigationEnvCfg:
    """Navigate Unitree Go1 toward a target on flat ground.

    zh_CN: 控制 Unitree Go1 在平地上朝目标位置导航。
    """
    robot = UnitreeGo1Robot()
    return _make_navigation_cfg(robot, action_scale=0.25, max_episode_seconds=20.0)


__all__ = ["make_anymal_c_navigation_flat_cfg", "make_go1_navigation_flat_cfg"]

# Registration side effects: pair each config factory with the shared ManagerEnv class.
registry.env("anymal_c_navigation_flat")(ManagerEnv)
registry.env("go1-navigation-flat")(ManagerEnv)
