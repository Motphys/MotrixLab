# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time actuator selections and declarations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection._names import _resolve_names

if TYPE_CHECKING:
    from motrix_env_core.sim import read
    from motrix_env_core.sim.model import (
        ActuatorControlRangeQuery,
        ActuatorDampingQuery,
        ActuatorForceRangeQuery,
        ActuatorKpQuery,
    )
    from motrix_env_core.sim.read import ActuatorCtrlQuery
    from motrix_env_core.sim.write import (
        ActuatorDampingWrite,
        ActuatorForceRangeWrite,
        ActuatorKpWrite,
        CtrlTargetsWrite,
    )


@dataclass(frozen=True)
class ActuatorSelector:
    """Select entity-local actuator keys, returning engine names in selected order.

    Literal names preserve declaration order. Patterns follow model order unless
    ``preserve_order`` requests pattern-group order, with no overlapping groups.
    Explicit ``entity=None`` selects scene-wide engine names in canonical actuator
    order; an entity name always uses that entity's local actuator keys.
    """

    entity: str | None = "robot"
    names: tuple[str, ...] | None = None
    patterns: tuple[str, ...] | None = None
    preserve_order: bool = False

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> tuple[str, ...]:
        if self.entity is None:
            available = entity_map.actuator_names
            if self.names is None and self.patterns is None:
                return available
            return _resolve_names(
                available,
                self.names,
                self.patterns,
                self.preserve_order,
                context=context,
            )
        try:
            actuators = entity_map.entities[self.entity].actuators
        except KeyError as error:
            raise ValueError(f"{context}: unknown entity {self.entity!r}.") from error
        names = _resolve_names(tuple(actuators), self.names, self.patterns, self.preserve_order, context=context)
        return tuple(actuators[name] for name in names)

    @property
    def ctrl(self) -> ActuatorCtrlQuery:
        """Declare selected actuator control reads without reading simulator state."""
        from motrix_env_core.sim.read import ActuatorCtrlQuery

        return ActuatorCtrlQuery(selection=self)

    @property
    def write(self) -> ActuatorWriteAccessor:
        """Create write declarations for this selection; never execute writes."""
        return ActuatorWriteAccessor(self)

    @property
    def default_kp(self) -> ActuatorKpQuery:
        """Declare nominal proportional gains in selected actuator order."""
        from motrix_env_core.sim.model import ActuatorKpQuery

        return ActuatorKpQuery(selection=self)

    @property
    def default_damping(self) -> ActuatorDampingQuery:
        """Declare nominal damping in selected actuator order."""
        from motrix_env_core.sim.model import ActuatorDampingQuery

        return ActuatorDampingQuery(selection=self)

    @property
    def default_range(self) -> ActuatorControlRangeQuery:
        """Declare nominal control ranges in selected actuator order."""
        from motrix_env_core.sim.model import ActuatorControlRangeQuery

        return ActuatorControlRangeQuery(selection=self)

    @property
    def default_force_range(self) -> ActuatorForceRangeQuery:
        """Declare nominal force ranges in selected actuator order."""
        from motrix_env_core.sim.model import ActuatorForceRangeQuery

        return ActuatorForceRangeQuery(selection=self)

    @property
    def kp(self) -> read.ActuatorKpQuery:
        """Read effective per-world actuator kp, including overrides."""
        from motrix_env_core.sim import read

        return read.ActuatorKpQuery(selection=self)

    @property
    def damping(self) -> read.ActuatorDampingQuery:
        """Read effective per-world actuator damping, including overrides."""
        from motrix_env_core.sim import read

        return read.ActuatorDampingQuery(selection=self)

    @property
    def force_range(self) -> read.ActuatorForceRangeQuery:
        """Read effective per-world actuator force range, including overrides."""
        from motrix_env_core.sim import read

        return read.ActuatorForceRangeQuery(selection=self)


@dataclass(frozen=True)
class ActuatorWriteAccessor:
    """Declaration-only control and parameter writes for selected actuators."""

    selection: ActuatorSelector

    @property
    def ctrl(self) -> CtrlTargetsWrite:
        from motrix_env_core.sim.write import CtrlTargetsWrite

        return CtrlTargetsWrite(selection=self.selection)

    @property
    def kp(self) -> ActuatorKpWrite:
        from motrix_env_core.sim.write import ActuatorKpWrite

        return ActuatorKpWrite(selection=self.selection)

    @property
    def damping(self) -> ActuatorDampingWrite:
        from motrix_env_core.sim.write import ActuatorDampingWrite

        return ActuatorDampingWrite(selection=self.selection)

    @property
    def force_range(self) -> ActuatorForceRangeWrite:
        from motrix_env_core.sim.write import ActuatorForceRangeWrite

        return ActuatorForceRangeWrite(selection=self.selection)
