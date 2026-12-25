# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Control transforms and model metadata shared by Piper consumers."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import KeyPoseCfg, MjcfFileCfg, RobotCfg, SceneCfg, SystemCameraCfg

_ASSETS = Path(__file__).parent / "assets" / "piper"
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))


@dataclass(frozen=True)
class PiperModelSpec:
    """Piper arm parameters read from the canonical MuJoCo model."""

    joint_names: tuple[str, ...]
    position_lower: tuple[float, ...]
    position_upper: tuple[float, ...]
    torque_limit: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]


@lru_cache(maxsize=1)
def piper_model_spec() -> PiperModelSpec:
    """Read arm limits and gains from ``assets/piper/piper.xml`` once."""
    root = ElementTree.parse(_ASSETS / "piper.xml").getroot()
    joints = {element.attrib["name"]: element for element in root.iter("joint")}
    actuators = {element.attrib["name"]: element for element in root.findall("./actuator/position")}
    lower: list[float] = []
    upper: list[float] = []
    torque: list[float] = []
    kp: list[float] = []
    kd: list[float] = []
    for name in ARM_JOINTS:
        try:
            joint = joints[name]
            actuator = actuators[name]
        except KeyError as error:
            raise ValueError(f"Piper XML is missing arm joint or actuator {name!r}") from error
        joint_range = tuple(float(value) for value in joint.attrib["range"].split())
        force_range = tuple(float(value) for value in actuator.attrib["forcerange"].split())
        if len(joint_range) != 2 or len(force_range) != 2:
            raise ValueError(f"Piper XML has malformed limits for {name!r}")
        lower.append(joint_range[0])
        upper.append(joint_range[1])
        torque.append(max(abs(force_range[0]), abs(force_range[1])))
        kp.append(float(actuator.attrib["kp"]))
        kd.append(float(joint.attrib["damping"]))
    return PiperModelSpec(
        joint_names=ARM_JOINTS,
        position_lower=tuple(lower),
        position_upper=tuple(upper),
        torque_limit=tuple(torque),
        kp=tuple(kp),
        kd=tuple(kd),
    )


@configclass(kw_only=True)
class PiperArm(RobotCfg):
    model: MjcfFileCfg = MjcfFileCfg(file=_ASSETS / "piper.xml")
    base_link_name: str = "piper_mount"
    key_pose: KeyPoseCfg = KeyPoseCfg(joint_names=list(ARM_JOINTS), poses={"default": [0.0] * len(ARM_JOINTS)})


def build_workbench_scene() -> SceneCfg:
    return SceneCfg(
        file=_ASSETS / "workbench.xml",
        system_camera=SystemCameraCfg(distance=1.4, elevation=-25.0, azimuth=135.0),
    )
