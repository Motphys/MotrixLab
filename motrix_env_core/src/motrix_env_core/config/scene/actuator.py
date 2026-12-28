# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Format-neutral joint actuator declarations for model instances."""

import math

from motrix_env_core.config import configclass
from motrix_env_core.config.scene._utils import Vec2, validate_range
from motrix_env_core.sim.selection._names import _resolve_names


@configclass(kw_only=True)
class ActuatorCfg:
    """One independently sampled actuator target-delay group, in control steps."""

    delay_min_lag: int = 0
    delay_max_lag: int = 0

    def validate(self) -> None:
        if type(self.delay_min_lag) is not int or type(self.delay_max_lag) is not int:
            raise TypeError("Actuator delay_min_lag and delay_max_lag must be integers.")
        if not 0 <= self.delay_min_lag <= self.delay_max_lag:
            raise ValueError("Actuator delay requires 0 <= delay_min_lag <= delay_max_lag.")


@configclass(kw_only=True)
class RefActuatorCfg(ActuatorCfg):
    """Wrap imported entity-local actuator names without editing their physics."""

    names: tuple[str, ...] | None = None
    patterns: tuple[str, ...] | None = None

    def validate(self) -> None:
        super().validate()
        if self.names is not None and self.patterns is not None:
            raise ValueError("RefActuatorCfg names and patterns are mutually exclusive.")

    def select_names(self, available: tuple[str, ...], *, context: str = "RefActuatorCfg") -> tuple[str, ...]:
        """Resolve imported local names using the standard selector ordering rules."""
        return _resolve_names(available, self.names, self.patterns, False, context=context)


@configclass(kw_only=True)
class JointActuatorCfg(ActuatorCfg):
    """New joint actuator using undecorated names in the imported model."""

    joint_name: str
    ctrl_range: Vec2 | None = None
    force_range: Vec2 | None = None

    def validate(self) -> None:
        super().validate()
        if not self.joint_name:
            raise ValueError("ActuatorCfg.joint_name must not be empty")
        validate_range("ActuatorCfg.ctrl_range", self.ctrl_range)
        validate_range("ActuatorCfg.force_range", self.force_range)


@configclass(kw_only=True)
class MotorActuatorCfg(JointActuatorCfg):
    """Direct joint effort motor with unit transmission and gain."""


@configclass(kw_only=True)
class PositionActuatorCfg(JointActuatorCfg):
    """Joint position servo with absolute damping coefficient kv."""

    kp: float
    kv: float = 0.0
    inherit_joint_range: bool = False

    def validate(self) -> None:
        super().validate()
        if self.inherit_joint_range and self.ctrl_range is not None:
            raise ValueError("PositionActuatorCfg.inherit_joint_range is mutually exclusive with ctrl_range")
        if not math.isfinite(self.kp) or self.kp <= 0.0:
            raise ValueError(f"PositionActuatorCfg.kp must be positive and finite, got {self.kp}")
        if not math.isfinite(self.kv) or self.kv < 0.0:
            raise ValueError(f"PositionActuatorCfg.kv must be non-negative and finite, got {self.kv}")
