# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Generic manager-based quadruped navigation task family and robot presets."""

from motrix_robots.anymal import AnymalC
from motrix_robots.unitree import UnitreeGo2Robot

from motrix_env_core import registry
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_envs.locomotion.quadruped.navigation.cfg import (
    QuadrupedNavigationEnvCfg,
    make_navigation_cfg,
)


@registry.envcfg("anymalc-navigation-flat")
def make_anymalc_navigation_flat_cfg() -> QuadrupedNavigationEnvCfg:
    """Navigate ANYmal-C toward a target on flat ground.

    zh_CN: 控制 ANYmal-C 在平地上朝目标位置导航。
    """
    return make_navigation_cfg(
        AnymalC(),
        termination_geoms=GeomSelector(entity="robot", names=("base",)),
    )


@registry.envcfg("go2-navigation-flat")
def make_go2_navigation_flat_cfg() -> QuadrupedNavigationEnvCfg:
    """Navigate Unitree Go2 toward a target on flat ground.

    zh_CN: 控制 Unitree Go2 在平地上朝目标位置导航。
    """
    return make_navigation_cfg(
        UnitreeGo2Robot(),
        termination_geoms=GeomSelector(
            entity="robot", names=("base_collision_0", "base_collision_1", "base_collision_2")
        ),
    )


__all__ = ["make_anymalc_navigation_flat_cfg", "make_go2_navigation_flat_cfg"]

# Registration side effects: pair each config factory with the shared ManagerBasedRLEnv class.
registry.env("anymalc-navigation-flat")(ManagerBasedRLEnv)
registry.env("go2-navigation-flat")(ManagerBasedRLEnv)
