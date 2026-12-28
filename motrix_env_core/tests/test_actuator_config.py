# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Format-neutral actuator declarations belong to model instances."""

import pytest
from omegaconf import OmegaConf

from motrix_env_core.config.scene.actuator import MotorActuatorCfg, PositionActuatorCfg, RefActuatorCfg
from motrix_env_core.config.scene.base import BodyCfg, RobotCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg


def test_body_actuator_defaults_and_instance_isolation():
    model = MjcfFileCfg(file="unused.xml")
    preserved = BodyCfg(model=model, base_link_name="base")
    removed = BodyCfg(model=model, base_link_name="base", actuators={})
    assert preserved.actuators is None
    assert removed.actuators == {}
    removed.actuators["motor"] = MotorActuatorCfg(joint_name="hinge")
    assert BodyCfg(model=model, base_link_name="base", actuators={}).actuators == {}
    robot = RobotCfg(model=model, base_link_name="base", actuators={"motor": MotorActuatorCfg(joint_name="hinge")})
    assert robot.actuators["motor"].joint_name == "hinge"


@pytest.mark.parametrize("kp,kv", [(0.0, 0.0), (-1.0, 0.0), (float("nan"), 0.0), (1.0, -1.0), (1.0, float("inf"))])
def test_position_actuator_validates_finite_gains(kp, kv):
    with pytest.raises(ValueError):
        PositionActuatorCfg(joint_name="hinge", kp=kp, kv=kv).validate()


def test_named_actuator_override_preserves_other_fields():
    body = BodyCfg(
        model=MjcfFileCfg(file="unused.xml"),
        base_link_name="base",
        actuators={"servo": PositionActuatorCfg(joint_name="hinge", kp=10.0, kv=1.0)},
    )
    cfg = OmegaConf.merge(OmegaConf.structured(body), {"actuators": {"servo": {"kp": 20.0}}})
    overridden = OmegaConf.to_object(cfg)
    assert overridden.actuators["servo"].kp == 20.0
    assert overridden.actuators["servo"].kv == 1.0
    assert overridden.actuators["servo"].joint_name == "hinge"
    assert body.actuators["servo"].kp == 10.0


@pytest.mark.parametrize("minimum,maximum", [(-1, 1), (2, 1)])
def test_actuator_delay_requires_ordered_nonnegative_bounds(minimum: int, maximum: int) -> None:
    with pytest.raises(ValueError, match="delay"):
        RefActuatorCfg(delay_min_lag=minimum, delay_max_lag=maximum).validate()


@pytest.mark.parametrize("bound", [True, 1.5, "1"])
@pytest.mark.parametrize("field", ["delay_min_lag", "delay_max_lag"])
def test_actuator_delay_requires_integer_bounds(field: str, bound: bool | float | str) -> None:
    actuator = RefActuatorCfg()
    setattr(actuator, field, bound)
    with pytest.raises(TypeError, match="integers"):
        actuator.validate()


def test_xml_wrapper_omegaconf_roundtrip_and_shared_delay():
    body = BodyCfg(
        model=MjcfFileCfg(file="unused.xml"),
        base_link_name="base",
        actuators={"legs": RefActuatorCfg(patterns=("leg.*",), delay_max_lag=3)},
    )
    config = OmegaConf.merge(OmegaConf.structured(body), {"actuators": {"legs": {"delay_min_lag": 1}}})
    restored = OmegaConf.to_object(config)
    wrapper = restored.actuators["legs"]
    assert isinstance(wrapper, RefActuatorCfg)
    assert tuple(wrapper.patterns) == ("leg.*",)
    assert (wrapper.delay_min_lag, wrapper.delay_max_lag) == (1, 3)
    assert body.actuators["legs"].delay_min_lag == 0
    assert wrapper.select_names(("arm", "leg2", "leg1")) == ("leg2", "leg1")


@pytest.mark.parametrize(
    "wrapper",
    [
        RefActuatorCfg(names=("missing",)),
        RefActuatorCfg(patterns=("none.*",)),
        RefActuatorCfg(names=("a",), patterns=("a",)),
        RefActuatorCfg(patterns=("a.*", ".*")),
    ],
)
def test_xml_wrapper_rejects_invalid_selection(wrapper):
    with pytest.raises(ValueError):
        wrapper.select_names(("a", "b"))


def test_position_actuator_range_sources_are_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        PositionActuatorCfg(joint_name="hinge", kp=1.0, inherit_joint_range=True, ctrl_range=(-1.0, 1.0)).validate()
