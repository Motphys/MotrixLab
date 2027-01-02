# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Go2 flat-ground control and walking training configurations."""

from copy import deepcopy

from motrix_robots.unitree import UnitreeGo2Robot

from motrix_env_core import registry
from motrix_env_core.config.scene import FlatTerrainCfg, HFieldTerrainCfg, KeyPoseCfg, SystemCameraCfg
from motrix_env_core.config.scene.actuator import PositionActuatorCfg
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_env_core.rl.manager.terminations import FuncTerminationCfg
from motrix_env_core.rl.mdp.terminations import colliding_termination
from motrix_env_core.sim.selection.geom import GeomPairSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.quadruped.walk.cfg import (
    QuadrupedSceneCfg,
    QuadrupedWalkCfg,
    QuadrupedWalkControlCfg,
    QuadrupedWalkTerrainSceneAssetsCfg,
)
from motrix_envs.locomotion.quadruped.walk.mdp.events import randomize_walk_base_mass

_JOINT_NAMES = tuple(f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf"))
_FLAT_DEFAULT_ANGLES = (0.1, 0.8, -1.8) * 4
_FLAT_TERMINATION_GEOMS = tuple(f"base_collision_{index}" for index in range(3)) + tuple(
    f"{leg}_{part}" for leg in ("fl", "fr", "rl", "rr") for part in ("thigh_0", "calf_0", "calf_1")
)


def _flat_robot() -> UnitreeGo2Robot:
    """Go2 with the flat-walk recipe's low-gain position servos and stance."""

    robot = UnitreeGo2Robot()
    robot.key_pose = KeyPoseCfg(joint_names=list(_JOINT_NAMES), poses={"default": list(_FLAT_DEFAULT_ANGLES)})
    robot.actuators = {
        name.removesuffix("_joint"): PositionActuatorCfg(
            joint_name=name,
            kp=20.0,
            kv=0.5,
            inherit_joint_range=True,
            force_range=(-23.7, 23.7),
        )
        for name in _JOINT_NAMES
    }
    return robot


def _flat_scene() -> QuadrupedSceneCfg:
    return QuadrupedSceneCfg(
        objs=StandardSceneObjsCfg(
            floor=FlatTerrainCfg(material="mat_ground", friction=(0.6, 0.005, 0.0001)), robot=_flat_robot()
        ),
    )


def make_go2_control_cfg() -> QuadrupedWalkControlCfg:
    """Start standing on flat ground and hold each external velocity command until changed."""
    cfg = QuadrupedWalkControlCfg(scene=_flat_scene())
    velocity = cfg.commands["velocity"].velocity
    velocity.standing_probability = 1.0
    velocity.resampling_seconds_range = None
    cfg.scene.system_camera = SystemCameraCfg(lookat=(0.0, 0.0, 0.3), distance=2.0, elevation=-21, azimuth=135)
    return cfg


@registry.envcfg("go2-walk-flat")
def make_go2_walk_flat_cfg() -> QuadrupedWalkCfg:
    """Track walking commands with Unitree Go2 on flat ground.

    zh_CN: 控制 Unitree Go2 在平地上跟踪行走指令。
    """
    cfg = QuadrupedWalkCfg(scene=_flat_scene())
    # Keep reset poses near the walking stance while retaining per-joint variation.
    cfg.events["reset_state"].params["joint_pos_scale_range"] = (0.8, 1.2)
    base = LinkSelector(names="base")
    cfg.events["randomize_mass"] = FuncEventCfg(
        mode="sim_reset",
        func=randomize_walk_base_mass,
        params={
            "nominal": base.default_mass,
            "scale_range": (1.0, 1.0),
            "offset_range": (-1.5, 1.5),
            "output": base.write.mass,
        },
    )
    cfg.terminations.update(
        {
            "collision": FuncTerminationCfg(
                func=colliding_termination,
                params={
                    "colliding": GeomPairSelector(
                        pairs=tuple(("floor", name) for name in _FLAT_TERMINATION_GEOMS)
                    ).colliding
                },
            )
        }
    )
    return cfg


@registry.envcfg("go2-walk-rough")
def make_go2_walk_rough_cfg() -> QuadrupedWalkCfg:
    """Track walking commands with Unitree Go2 on a procedural rough height field.

    zh_CN: 控制 Unitree Go2 在程序化粗糙高度场上跟踪行走指令。
    """
    cfg = deepcopy(make_go2_walk_flat_cfg())
    cfg.scene.assets = QuadrupedWalkTerrainSceneAssetsCfg()
    cfg.scene.objs.floor = HFieldTerrainCfg(hfield="terrain", material="mat_ground", friction=(0.6, 0.005, 0.0001))
    cfg.events["reset_state"].params["spawn_xy_range"] = 4.0
    return cfg


registry.env("go2-walk-flat")(ManagerBasedRLEnv)
registry.env("go2-walk-rough")(ManagerBasedRLEnv)
