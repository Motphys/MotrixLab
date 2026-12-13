# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time geom selections and declarations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection._names import _resolve_engine_names, _resolve_names

if TYPE_CHECKING:
    from motrix_env_core.sim.model import GeomContactImpedanceQuery, GeomContactResponseQuery
    from motrix_env_core.sim.read import (
        GeomLinearVelocityQuery,
        GeomPairCollidingQuery,
        GeomPositionQuery,
        GeomQuaternionQuery,
    )
    from motrix_env_core.sim.write import (
        GeomContactImpedanceWrite,
        GeomContactResponseWrite,
        GeomFrictionWrite,
        GeomPoseWrite,
    )


@dataclass(frozen=True)
class GeomSelector:
    """Select one scene entity's geoms using JointSelector ordering rules.

    Entities can be articulated bodies or standalone scene geometries. ``names``
    declares the targets: a ``str`` selects exactly one geom and resolves to a
    scalar engine name; a tuple selects a collection and retains the geom axis.
    Names and patterns address entity-local geom keys, never inferred from link
    names. Explicit ``entity=None`` requires exact engine names; discovery and
    patterns are not supported in this mode.
    """

    entity: str | None = "robot"
    names: tuple[str, ...] | str | None = None
    patterns: tuple[str, ...] | None = None
    preserve_order: bool = False

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> str | tuple[str, ...]:
        scalar = isinstance(self.names, str)
        names = (self.names,) if scalar else self.names
        if self.entity is None:
            targets = _resolve_engine_names(names, self.patterns, context=context)
        else:
            try:
                geoms = entity_map.entities[self.entity].geoms
            except KeyError as error:
                raise ValueError(f"{context}: unknown entity {self.entity!r}.") from error
            names = _resolve_names(tuple(geoms), names, self.patterns, self.preserve_order, context=context)
            targets = tuple(geoms[name] for name in names)
        return targets[0] if scalar else targets

    @property
    def position(self) -> GeomPositionQuery:
        """Declare world positions with the selected scalar or collection layout."""
        from motrix_env_core.sim.read import GeomPositionQuery

        return GeomPositionQuery(selection=self)

    @property
    def quaternion(self) -> GeomQuaternionQuery:
        """Declare world xyzw quaternions with the selected layout."""
        from motrix_env_core.sim.read import GeomQuaternionQuery

        return GeomQuaternionQuery(selection=self)

    @property
    def linear_velocity(self) -> GeomLinearVelocityQuery:
        """Declare world linear velocities with the selected layout."""
        from motrix_env_core.sim.read import GeomLinearVelocityQuery

        return GeomLinearVelocityQuery(selection=self)

    @property
    def write(self) -> GeomWriteAccessor:
        """Create parameter write declarations for this selection."""
        return GeomWriteAccessor(self)

    @property
    def contact_response(self) -> GeomContactResponseQuery:
        """Declare nominal contact_response values in selected order."""
        from motrix_env_core.sim.model import GeomContactResponseQuery

        return GeomContactResponseQuery(selection=self)

    @property
    def contact_impedance(self) -> GeomContactImpedanceQuery:
        """Declare nominal contact_impedance values in selected order."""
        from motrix_env_core.sim.model import GeomContactImpedanceQuery

        return GeomContactImpedanceQuery(selection=self)


@dataclass(frozen=True)
class GeomPairSelector:
    """Select explicit ordered pairs of exact engine geom names."""

    pairs: tuple[tuple[str, str], ...]

    @property
    def colliding(self) -> GeomPairCollidingQuery:
        """Declare collision indicators in selected pair order."""
        from motrix_env_core.sim.read import GeomPairCollidingQuery

        return GeomPairCollidingQuery(selection=self)

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> tuple[tuple[str, str], ...]:
        return self.pairs


@dataclass(frozen=True)
class GeomCartesianSelector:
    """Select the Cartesian product of two geom collections, first-major."""

    first: GeomSelector
    second: GeomSelector

    @property
    def colliding(self) -> GeomPairCollidingQuery:
        """Declare collision indicators in selected pair order."""
        from motrix_env_core.sim.read import GeomPairCollidingQuery

        return GeomPairCollidingQuery(selection=self)

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> tuple[tuple[str, str], ...]:
        first = self.first.resolve(entity_map, context=f"{context}.first")
        second = self.second.resolve(entity_map, context=f"{context}.second")
        first = (first,) if isinstance(first, str) else first
        second = (second,) if isinstance(second, str) else second
        return tuple((a, b) for a in first for b in second)


@dataclass(frozen=True)
class GeomWriteAccessor:
    """Declaration-only parameter writes for selected geoms."""

    selection: GeomSelector

    @property
    def pose(self) -> GeomPoseWrite:
        """Declare absolute parent-local xyz + xyzw pose overrides."""
        from motrix_env_core.sim.write import GeomPoseWrite

        return GeomPoseWrite(selection=self.selection)

    @property
    def friction(self) -> GeomFrictionWrite:
        from motrix_env_core.sim.write import GeomFrictionWrite

        return GeomFrictionWrite(selection=self.selection)

    @property
    def contact_response(self) -> GeomContactResponseWrite:
        from motrix_env_core.sim.write import GeomContactResponseWrite

        return GeomContactResponseWrite(selection=self.selection)

    @property
    def contact_impedance(self) -> GeomContactImpedanceWrite:
        from motrix_env_core.sim.write import GeomContactImpedanceWrite

        return GeomContactImpedanceWrite(selection=self.selection)
