# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest

from motrix_env_core.config.scene.sensor import ActuatorForceSensorCfg


def test_actuator_force_sensor_requires_sensor_and_actuator_names() -> None:
    ActuatorForceSensorCfg(actuator="motor").validate("force")
    with pytest.raises(ValueError, match="Scene sensor name"):
        ActuatorForceSensorCfg(actuator="motor").validate("")
    with pytest.raises(ValueError, match="actuator must not be empty"):
        ActuatorForceSensorCfg(actuator="").validate("force")
