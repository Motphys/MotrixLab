# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Go1 walking presets with explicit Manager group overrides."""

from copy import deepcopy

from motrix_robots.unitree import UnitreeGo1Robot

from motrix_env_core import registry
from motrix_env_core.config.scene import ActuatorForceSensorCfg, FlatTerrainCfg, HFieldTerrainCfg, KeyPoseCfg
from motrix_env_core.config.scene.actuator import PositionActuatorCfg
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg
from motrix_env_core.mdp.terminations import colliding_termination
from motrix_env_core.sim.model import LinkMassQuery
from motrix_env_core.sim.selection.geom import GeomPairSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.quadruped.walk.cfg import (
    QuadrupedSceneCfg,
    QuadrupedTaskSensorsCfg,
    QuadrupedWalkCfg,
    QuadrupedWalkTerrainSceneAssetsCfg,
)
from motrix_envs.locomotion.quadruped.walk.mdp.events import randomize_walk_base_mass

# Match the source MJCF's body-joint and actuator order.
_JOINT_NAMES = tuple(f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf"))
_DEFAULT_ANGLES = (0.1, 0.8, -1.8) * 4


def _walk_robot() -> UnitreeGo1Robot:
    """Go1 low-gain walking servos and stance in native model order."""

    robot = UnitreeGo1Robot()
    robot.key_pose = KeyPoseCfg(joint_names=list(_JOINT_NAMES), poses={"default": list(_DEFAULT_ANGLES)})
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


@registry.envcfg("go1-walk-flat")
def make_go1_walk_flat_cfg() -> QuadrupedWalkCfg:
    """Track walking commands with Unitree Go1 on flat ground.

    zh_CN: 控制 Unitree Go1 在平地上跟踪行走指令。
    """
    cfg = QuadrupedWalkCfg(
        scene=QuadrupedSceneCfg(
            objs=StandardSceneObjsCfg(
                floor=FlatTerrainCfg(material="mat_ground", friction=(0.6, 0.005, 0.0001)), robot=_walk_robot()
            ),
            sensors=QuadrupedTaskSensorsCfg(
                force_0=ActuatorForceSensorCfg(actuator="FR_hip"),
                force_1=ActuatorForceSensorCfg(actuator="FR_thigh"),
                force_2=ActuatorForceSensorCfg(actuator="FR_calf"),
                force_3=ActuatorForceSensorCfg(actuator="FL_hip"),
                force_4=ActuatorForceSensorCfg(actuator="FL_thigh"),
                force_5=ActuatorForceSensorCfg(actuator="FL_calf"),
                force_6=ActuatorForceSensorCfg(actuator="RR_hip"),
                force_7=ActuatorForceSensorCfg(actuator="RR_thigh"),
                force_8=ActuatorForceSensorCfg(actuator="RR_calf"),
                force_9=ActuatorForceSensorCfg(actuator="RL_hip"),
                force_10=ActuatorForceSensorCfg(actuator="RL_thigh"),
                force_11=ActuatorForceSensorCfg(actuator="RL_calf"),
            ),
        )
    )
    base = LinkSelector(names="trunk")
    cfg.events["randomize_mass"] = FuncEventCfg(
        mode="reset",
        func=randomize_walk_base_mass,
        params={
            "nominal": LinkMassQuery(selection=base),
            "scale_range": (1.0, 1.0),
            "offset_range": (-1.5, 1.5),
            "output": base.write.mass,
        },
    )
    cfg.terminations.update(
        {
            "collision": FuncTerminationCfg(
                func=colliding_termination,
                params={"colliding": GeomPairSelector(pairs=(("floor", "trunk"),)).colliding},
            )
        }
    )
    return cfg


@registry.envcfg("go1-walk-rough")
def make_go1_walk_rough_cfg() -> QuadrupedWalkCfg:
    """Track walking commands with Unitree Go1 on a procedural rough height field.

    zh_CN: 控制 Unitree Go1 在程序化粗糙高度场上跟踪行走指令。
    """
    cfg = deepcopy(make_go1_walk_flat_cfg())
    cfg.scene.assets = QuadrupedWalkTerrainSceneAssetsCfg()
    cfg.scene.objs.floor = HFieldTerrainCfg(hfield="terrain", material="mat_ground", friction=(0.6, 0.005, 0.0001))
    cfg.events["reset_state"].params["spawn_xy_range"] = 4.0
    return cfg


registry.env("go1-walk-flat")(ManagerEnv)
registry.env("go1-walk-rough")(ManagerEnv)
