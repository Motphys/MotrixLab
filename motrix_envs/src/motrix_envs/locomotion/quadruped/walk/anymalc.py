# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""ANYmal-C presets provide explicit frame/contact resources and task differences."""

from copy import deepcopy

import torch
from motrix_robots.anymal import AnymalC

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    ActuatorForceSensorCfg,
    ContactReportField,
    ContactSensorCfg,
    ContactSensorReduce,
    FlatTerrainCfg,
    FrameObjectKind,
    FrameRefKind,
    FrameSensorCfg,
    FrameSensorType,
    HFieldTerrainCfg,
)
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg
from motrix_env_core.mdp.terminations import colliding_termination
from motrix_env_core.sim.model import LinkMassQuery
from motrix_env_core.sim.selection.geom import GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.quadruped.walk.cfg import (
    QuadrupedSceneCfg,
    QuadrupedTaskSensorsCfg,
    QuadrupedWalkCfg,
    QuadrupedWalkTerrainSceneAssetsCfg,
)
from motrix_envs.locomotion.quadruped.walk.mdp.events import randomize_walk_base_mass


@configclass
class AnymalCWalkSensorsCfg(QuadrupedTaskSensorsCfg):
    """Quadruped contact sensors plus the ANYmal-C frame sensors its MJCF lacks."""

    front_left_contact: ContactSensorCfg = ContactSensorCfg(
        geom1="floor",
        geom2="LF_FOOT",
        reduce=ContactSensorReduce.netforce,
        data=[ContactReportField.found, ContactReportField.force],
    )
    front_right_contact: ContactSensorCfg = ContactSensorCfg(
        geom1="floor",
        geom2="RF_FOOT",
        reduce=ContactSensorReduce.netforce,
        data=[ContactReportField.found, ContactReportField.force],
    )
    rear_left_contact: ContactSensorCfg = ContactSensorCfg(
        geom1="floor",
        geom2="LH_FOOT",
        reduce=ContactSensorReduce.netforce,
        data=[ContactReportField.found, ContactReportField.force],
    )
    rear_right_contact: ContactSensorCfg = ContactSensorCfg(
        geom1="floor",
        geom2="RH_FOOT",
        reduce=ContactSensorReduce.netforce,
        data=[ContactReportField.found, ContactReportField.force],
    )

    force_0: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="LF_HAA")
    force_1: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="LF_HFE")
    force_2: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="LF_KFE")
    force_3: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RF_HAA")
    force_4: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RF_HFE")
    force_5: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RF_KFE")
    force_6: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="LH_HAA")
    force_7: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="LH_HFE")
    force_8: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="LH_KFE")
    force_9: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RH_HAA")
    force_10: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RH_HFE")
    force_11: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RH_KFE")

    local_linvel: FrameSensorCfg = FrameSensorCfg(
        object_type=FrameObjectKind.site,
        object_name="imu_site",
        sensor_type=FrameSensorType.framelinvel,
        ref_kind=FrameRefKind.local,
    )
    upvector: FrameSensorCfg = FrameSensorCfg(
        object_type=FrameObjectKind.site,
        object_name="imu_site",
        sensor_type=FrameSensorType.zaxis,
    )
    FL_pos: FrameSensorCfg = FrameSensorCfg(
        object_type=FrameObjectKind.geom,
        object_name="LF_FOOT",
        sensor_type=FrameSensorType.framepos,
        ref_kind=FrameRefKind.object,
        ref_object_type=FrameObjectKind.site,
        ref_object_name="imu_site",
    )
    FR_pos: FrameSensorCfg = FrameSensorCfg(
        object_type=FrameObjectKind.geom,
        object_name="RF_FOOT",
        sensor_type=FrameSensorType.framepos,
        ref_kind=FrameRefKind.object,
        ref_object_type=FrameObjectKind.site,
        ref_object_name="imu_site",
    )
    RL_pos: FrameSensorCfg = FrameSensorCfg(
        object_type=FrameObjectKind.geom,
        object_name="LH_FOOT",
        sensor_type=FrameSensorType.framepos,
        ref_kind=FrameRefKind.object,
        ref_object_type=FrameObjectKind.site,
        ref_object_name="imu_site",
    )
    RR_pos: FrameSensorCfg = FrameSensorCfg(
        object_type=FrameObjectKind.geom,
        object_name="RH_FOOT",
        sensor_type=FrameSensorType.framepos,
        ref_kind=FrameRefKind.object,
        ref_object_type=FrameObjectKind.site,
        ref_object_name="imu_site",
    )


def _make_cfg() -> QuadrupedWalkCfg:
    cfg = QuadrupedWalkCfg(
        scene=QuadrupedSceneCfg(
            objs=StandardSceneObjsCfg(
                floor=FlatTerrainCfg(material="mat_ground", friction=(0.6, 0.005, 0.0001)), robot=AnymalC()
            ),
            sensors=AnymalCWalkSensorsCfg(),
        )
    )
    gyro = SensorSelector(names=("base_gyro",)).values
    cfg.commands["velocity"].feet.world_positions = GeomSelector(
        names=("LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT"), preserve_order=True
    ).position
    for group in cfg.observations.values():
        group.terms["gyro"].params["signal"] = gyro
    cfg.events["reset_state"].params.update(initial_position=torch.tensor((0.0, 0.0, 0.5)), spawn_xy_range=0.0)
    cfg.rewards["tracking_ang_vel"].params["gyro"] = gyro
    cfg.rewards["ang_vel_xy"].params["angular_velocity"] = gyro
    cfg.rewards["swing_feet_z"].params["target_foot_height"] = 0.05
    base = LinkSelector(names="base")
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
    cfg.terminations["collision"] = FuncTerminationCfg(
        func=colliding_termination,
        params={"colliding": GeomPairSelector(pairs=(("floor", "base"),)).colliding},
    )
    return cfg


@registry.envcfg("anymalc-walk-flat")
def make_anymalc_walk_flat_cfg() -> QuadrupedWalkCfg:
    """Track locomotion commands with ANYmal-C on flat ground.

    zh_CN: 控制 ANYmal-C 在平地上跟踪行走指令。
    """
    return _make_cfg()


@registry.envcfg("anymalc-walk-rough")
def make_anymalc_walk_rough_cfg() -> QuadrupedWalkCfg:
    """Track walking commands with ANYmal-C on a procedural rough height field.

    zh_CN: 控制 ANYmal-C 在程序化粗糙高度场上跟踪行走指令。
    """
    cfg = deepcopy(_make_cfg())
    cfg.scene.assets = QuadrupedWalkTerrainSceneAssetsCfg()
    cfg.scene.objs.floor = HFieldTerrainCfg(hfield="terrain", material="mat_ground", friction=(0.6, 0.005, 0.0001))
    cfg.events["reset_state"].params["spawn_xy_range"] = 4.0
    return cfg


registry.env("anymalc-walk-flat")(ManagerEnv)
registry.env("anymalc-walk-rough")(ManagerEnv)
