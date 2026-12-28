# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from motrix_env_core.config.scene._utils import Vec2, Vec3, Vec4
from motrix_env_core.config.scene.actuator import ActuatorCfg, MotorActuatorCfg, PositionActuatorCfg
from motrix_env_core.config.scene.asset import (
    HFieldAssetCfg,
    MaterialCfg,
    NoiseTerrainGeneratorCfg,
    ProceduralHFieldAssetCfg,
    SkyboxCfg,
    TerrainGeneratorCfg,
    TextureCfg,
)
from motrix_env_core.config.scene.base import (
    BodyCfg,
    KeyPoseCfg,
    ModelFileCfg,
    RobotCfg,
    SceneAssetCfg,
    SceneAssetsCfg,
    SceneCfg,
    SceneObjCfg,
    SceneObjsCfg,
    SceneSensorCfg,
    SceneSensorsCfg,
    SceneVisualCfg,
    SystemCameraCfg,
)
from motrix_env_core.config.scene.compiler import SceneCompiler
from motrix_env_core.config.scene.geometry import FlatTerrainCfg, GeomCfg, HFieldTerrainCfg
from motrix_env_core.config.scene.light import LightCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg
from motrix_env_core.config.scene.sensor import (
    ActuatorForceSensorCfg,
    ContactMatchKind,
    ContactReportField,
    ContactSensorCfg,
    ContactSensorReduce,
    FrameObjectKind,
    FrameRefKind,
    FrameSensorCfg,
    FrameSensorType,
)
from motrix_env_core.config.scene.site import SiteCfg
from motrix_env_core.config.scene.terrain import (
    CompositeTerrainGeneratorCfg,
    DiscreteObstaclesTerrainGeneratorCfg,
    FlatTerrainGeneratorCfg,
    PyramidSlopeTerrainGeneratorCfg,
    QuantizedTerrainGeneratorCfg,
    StairsTerrainGeneratorCfg,
    TerrainRegionCfg,
    grid_terrain,
)
from motrix_env_core.config.scene.urdf import (
    JointCfg,
    UrdfFileCfg,
    UrdfGeomCfg,
)
from motrix_env_core.config.scene.validation import validate_scene_cfg

__all__ = [
    "ActuatorCfg",
    "ActuatorForceSensorCfg",
    "BodyCfg",
    "ContactMatchKind",
    "ContactReportField",
    "CompositeTerrainGeneratorCfg",
    "ContactSensorCfg",
    "ContactSensorReduce",
    "DiscreteObstaclesTerrainGeneratorCfg",
    "FlatTerrainCfg",
    "FlatTerrainGeneratorCfg",
    "FrameObjectKind",
    "FrameRefKind",
    "FrameSensorCfg",
    "FrameSensorType",
    "GeomCfg",
    "HFieldAssetCfg",
    "HFieldTerrainCfg",
    "JointCfg",
    "KeyPoseCfg",
    "LightCfg",
    "MaterialCfg",
    "MjcfFileCfg",
    "ModelFileCfg",
    "MotorActuatorCfg",
    "NoiseTerrainGeneratorCfg",
    "PositionActuatorCfg",
    "ProceduralHFieldAssetCfg",
    "PyramidSlopeTerrainGeneratorCfg",
    "QuantizedTerrainGeneratorCfg",
    "StairsTerrainGeneratorCfg",
    "TerrainRegionCfg",
    "TerrainGeneratorCfg",
    "TextureCfg",
    "UrdfGeomCfg",
    "UrdfFileCfg",
    "Vec2",
    "Vec3",
    "Vec4",
    "grid_terrain",
    "RobotCfg",
    "SceneAssetCfg",
    "SceneAssetsCfg",
    "SceneCfg",
    "SceneCompiler",
    "SceneObjCfg",
    "SceneObjsCfg",
    "SceneSensorCfg",
    "SceneSensorsCfg",
    "SceneVisualCfg",
    "SiteCfg",
    "SkyboxCfg",
    "SystemCameraCfg",
    "validate_scene_cfg",
]
