# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest

from motrix_env_core.config import configclass
from motrix_env_core.config.scene.base import SceneCfg, SceneSensorsCfg
from motrix_env_core.config.scene.sensor import ActuatorForceSensorCfg
from motrix_env_core.config.sim import SimCfg

mj = pytest.importorskip("mujoco")
from motrix_env_mujoco.compiler import MuJoCoSceneCompiler  # noqa: E402


def motor_scene(tmp_path: Path, actuator: str = "motor_b") -> SceneCfg:
    path = tmp_path / "motor.xml"
    path.write_text(
        '<mujoco><option gravity="0 0 0"/><worldbody>'
        '<body name="a"><joint name="ja"/><geom type="sphere" size=".1" mass="1"/></body>'
        '<body name="b" pos="1 0 0"><joint name="jb"/><geom type="sphere" size=".1" mass="1"/></body>'
        '</worldbody><actuator><motor name="motor_a" joint="ja" forcelimited="true" forcerange="-1 1"/>'
        '<motor name="motor_b" joint="jb" forcelimited="true" forcerange="-1 1"/></actuator></mujoco>'
    )

    @configclass
    class Sensors(SceneSensorsCfg):
        force_b: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator=actuator)
        force_a: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="motor_a")

    return SceneCfg(file=path, sensors=Sensors())


def test_force_sensor_measures_saturated_actuator_output_in_named_order(tmp_path: Path) -> None:
    model = MuJoCoSceneCompiler().compile(motor_scene(tmp_path), SimCfg())
    data = mj.MjData(model)
    data.ctrl[:] = [2, -2]
    mj.mj_step(model, data)
    np.testing.assert_allclose(data.sensordata, [-1, 1])
    data.ctrl[:] = [-2, 2]
    mj.mj_step(model, data)
    np.testing.assert_allclose(data.sensordata, [1, -1])
    assert model.sensor("force_b").objid == model.actuator("motor_b").id
    assert model.sensor("force_a").objid == model.actuator("motor_a").id


def test_unknown_actuator_is_rejected_during_compile(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing"):
        MuJoCoSceneCompiler().compile(motor_scene(tmp_path, "missing"), SimCfg())
