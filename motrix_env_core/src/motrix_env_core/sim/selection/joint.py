# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time joint selections and declarations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection._names import _resolve_engine_names, _resolve_names

if TYPE_CHECKING:
    from motrix_env_core.sim import read
    from motrix_env_core.sim.model import (
        InitialJointPositionQuery,
        JointArmatureQuery,
        JointDampingQuery,
        JointFrictionLossQuery,
        JointPositionLimitsQuery,
    )
    from motrix_env_core.sim.read import JointPositionQuery, JointVelocityQuery
    from motrix_env_core.sim.write import (
        JointArmatureWrite,
        JointDampingWrite,
        JointFrictionLossWrite,
        JointPositionWrite,
        JointVelocityWrite,
    )


@dataclass(frozen=True)
class JointSelector:
    """Select one entity's joints, using literal names or full-match regexes.

    Names and patterns address entity-local joint keys; resolution returns
    engine joint names. Unset names/patterns select every joint, requiring a
    nonempty result. Literal names always keep their declared order. Regexes keep
    model order unless ``preserve_order`` requests pattern-group order (model order within
    each group). Each pattern must match, and groups must not overlap.
    Explicit ``entity=None`` requires exact engine names, without discovery or
    patterns.
    """

    entity: str | None = "robot"
    names: tuple[str, ...] | None = None
    patterns: tuple[str, ...] | None = None
    preserve_order: bool = False

    def resolve_local_names(self, entity_map: SceneEntityMap, *, context: str = "selection") -> tuple[str, ...]:
        """Select local joint keys for aligning entity-local model inputs."""
        if self.entity is None:
            raise ValueError(f"{context}: local joint names require an entity selection.")
        try:
            joints = entity_map.entities[self.entity].joints
        except KeyError as error:
            raise ValueError(f"{context}: unknown entity {self.entity!r}.") from error
        return _resolve_names(tuple(joints), self.names, self.patterns, self.preserve_order, context=context)

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> tuple[str, ...]:
        """Resolve local keys or explicit engine names without mutating the declaration."""
        if self.entity is None:
            return _resolve_engine_names(self.names, self.patterns, context=context)
        names = self.resolve_local_names(entity_map, context=context)
        joints = entity_map.entities[self.entity].joints
        return tuple(joints[name] for name in names)

    @property
    def write(self) -> JointWriteAccessor:
        """Create write declarations for this selection; never execute writes."""
        return JointWriteAccessor(self)

    @property
    def position(self) -> JointPositionQuery:
        """Declare position reads for this selection without resolving or reading."""
        # Query definitions import selectors; defer this reverse dependency.
        from motrix_env_core.sim.read import JointPositionQuery

        return JointPositionQuery(selection=self)

    @property
    def velocity(self) -> JointVelocityQuery:
        """Declare velocity reads for this selection without resolving or reading."""
        from motrix_env_core.sim.read import JointVelocityQuery

        return JointVelocityQuery(selection=self)

    @property
    def default_position(self) -> InitialJointPositionQuery:
        """Declare selected initial key-pose positions, resolved at build time."""
        from motrix_env_core.sim.model import InitialJointPositionQuery

        return InitialJointPositionQuery(selection=self)

    @property
    def default_position_limits(self) -> JointPositionLimitsQuery:
        """Declare selected lower/upper joint limits, resolved at build time."""
        from motrix_env_core.sim.model import JointPositionLimitsQuery

        return JointPositionLimitsQuery(selection=self)

    @property
    def default_armature(self) -> JointArmatureQuery:
        """Declare nominal armature values in selected order."""
        from motrix_env_core.sim.model import JointArmatureQuery

        return JointArmatureQuery(selection=self)

    @property
    def default_damping(self) -> JointDampingQuery:
        """Declare nominal damping values in selected order."""
        from motrix_env_core.sim.model import JointDampingQuery

        return JointDampingQuery(selection=self)

    @property
    def default_friction_loss(self) -> JointFrictionLossQuery:
        """Declare nominal friction_loss values in selected order."""
        from motrix_env_core.sim.model import JointFrictionLossQuery

        return JointFrictionLossQuery(selection=self)

    @property
    def armature(self) -> read.JointArmatureQuery:
        """Read effective per-world joint armature, including overrides."""
        from motrix_env_core.sim import read

        return read.JointArmatureQuery(selection=self)

    @property
    def damping(self) -> read.JointDampingQuery:
        """Read effective per-world joint damping, including overrides."""
        from motrix_env_core.sim import read

        return read.JointDampingQuery(selection=self)

    @property
    def friction_loss(self) -> read.JointFrictionLossQuery:
        """Read effective per-world joint friction loss, including overrides."""
        from motrix_env_core.sim import read

        return read.JointFrictionLossQuery(selection=self)


@dataclass(frozen=True)
class JointWriteAccessor:
    """Declaration-only writes for selected one-DOF joints."""

    selection: JointSelector

    @property
    def position(self) -> JointPositionWrite:
        from motrix_env_core.sim.write import JointPositionWrite

        return JointPositionWrite(selection=self.selection)

    @property
    def velocity(self) -> JointVelocityWrite:
        from motrix_env_core.sim.write import JointVelocityWrite

        return JointVelocityWrite(selection=self.selection)

    @property
    def armature(self) -> JointArmatureWrite:
        from motrix_env_core.sim.write import JointArmatureWrite

        return JointArmatureWrite(selection=self.selection)

    @property
    def damping(self) -> JointDampingWrite:
        from motrix_env_core.sim.write import JointDampingWrite

        return JointDampingWrite(selection=self.selection)

    @property
    def friction_loss(self) -> JointFrictionLossWrite:
        from motrix_env_core.sim.write import JointFrictionLossWrite

        return JointFrictionLossWrite(selection=self.selection)
