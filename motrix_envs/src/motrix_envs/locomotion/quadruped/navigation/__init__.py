# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Generic manager-based quadruped navigation task family and robot presets."""

from motrix_robots.anymal import AnymalC
from motrix_robots.quadruped import QuadrupedRobotCfg
from motrix_robots.unitree import UnitreeGo2Robot

from motrix_env_core import registry
from motrix_env_core.manager import ManagerEnv
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_envs.locomotion.quadruped.navigation.cfg import (
    NavigationSceneCfg,
    NavigationSceneObjsCfg,
    QuadrupedNavigationEnvCfg,
    make_navigation_terminations_cfg,
)


def _make_navigation_cfg(robot: QuadrupedRobotCfg) -> QuadrupedNavigationEnvCfg:
    return QuadrupedNavigationEnvCfg(
        scene=NavigationSceneCfg(objs=NavigationSceneObjsCfg(robot=robot)),
    )


@registry.envcfg("anymalc-navigation-flat")
def make_anymalc_navigation_flat_cfg() -> QuadrupedNavigationEnvCfg:
    """Navigate ANYmal-C toward a target on flat ground.

    zh_CN: 控制 ANYmal-C 在平地上朝目标位置导航。
    """
    return _make_navigation_cfg(AnymalC())


@registry.envcfg("go2-navigation-flat")
def make_go2_navigation_flat_cfg() -> QuadrupedNavigationEnvCfg:
    """Navigate Unitree Go2 toward a target on flat ground.

    zh_CN: 控制 Unitree Go2 在平地上朝目标位置导航。
    """
    cfg = _make_navigation_cfg(UnitreeGo2Robot())
    cfg.terminations = make_navigation_terminations_cfg(
        GeomSelector(entity="robot", names=("base_collision_0", "base_collision_1", "base_collision_2"))
    )
    return cfg


__all__ = ["make_anymalc_navigation_flat_cfg", "make_go2_navigation_flat_cfg"]

# Registration side effects: pair each config factory with the shared ManagerEnv class.
registry.env("anymalc-navigation-flat")(ManagerEnv)
registry.env("go2-navigation-flat")(ManagerEnv)
