# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time body selections and declarations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection._names import _resolve_engine_names
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector

if TYPE_CHECKING:
    from motrix_env_core.sim.model import InitialBasePositionQuery, InitialBaseQuaternionQuery
    from motrix_env_core.sim.write import (
        BodyAngularVelocityWrite,
        BodyLinearVelocityWrite,
        BodyPositionWrite,
        BodyRotationWrite,
        KinematicBodyPositionWrite,
        KinematicBodyRotationWrite,
    )


@dataclass(frozen=True)
class BodySelector:
    """Select an entity's root body or exact engine body roots in declared order.

    An entity selection does not accept names and resolves to a scalar root.
    String engine names resolve to scalars; tuples retain the body axis.
    Explicit ``entity=None`` requires nonempty, unique engine names, without
    discovery or patterns. Backend compilation validates exact engine targets.
    """

    entity: str | None = "robot"
    names: str | tuple[str, ...] | None = None

    @property
    def root(self) -> RootLinkSelector | LinkSelector:
        """Declare root-link signals with the same scalar or collection layout."""
        if self.entity is not None:
            if self.names is not None:
                raise ValueError("BodySelector.root: names require entity=None; an entity selects its configured root.")
            return RootLinkSelector(entity=self.entity)
        scalar = isinstance(self.names, str)
        names = _resolve_engine_names((self.names,) if scalar else self.names, None, context="BodySelector.root")
        return LinkSelector(entity=None, names=names[0] if scalar else names)

    @property
    def write(self) -> BodyWriteAccessor:
        """Create body writes using the selected scalar or collection layout."""
        return BodyWriteAccessor(self)

    @property
    def default_position(self) -> InitialBasePositionQuery:
        """Declare initial world positions, shape (3,) or (B, 3), at build time."""
        from motrix_env_core.sim.model import InitialBasePositionQuery

        return InitialBasePositionQuery(selection=self)

    @property
    def default_quaternion(self) -> InitialBaseQuaternionQuery:
        """Declare initial world xyzw quaternions, shape (4,) or (B, 4), at build time."""
        from motrix_env_core.sim.model import InitialBaseQuaternionQuery

        return InitialBaseQuaternionQuery(selection=self)

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> str | tuple[str, ...]:
        """Resolve body roots, preserving the declared scalar or collection form."""
        if self.entity is None:
            scalar = isinstance(self.names, str)
            names = _resolve_engine_names((self.names,) if scalar else self.names, None, context=context)
            return names[0] if scalar else names
        if self.names is not None:
            raise ValueError(f"{context}: names require entity=None; an entity selects its configured root.")
        return RootLinkSelector(entity=self.entity).resolve(entity_map, context=context)


@dataclass(frozen=True)
class BodyWriteAccessor:
    """Declaration-only writes for selected scalar or collection body roots."""

    selection: BodySelector

    @property
    def position(self) -> BodyPositionWrite:
        from motrix_env_core.sim.write import BodyPositionWrite

        return BodyPositionWrite(selection=self.selection)

    @property
    def quaternion(self) -> BodyRotationWrite:
        from motrix_env_core.sim.write import BodyRotationWrite

        return BodyRotationWrite(selection=self.selection)

    @property
    def linear_velocity(self) -> BodyLinearVelocityWrite:
        from motrix_env_core.sim.write import BodyLinearVelocityWrite

        return BodyLinearVelocityWrite(selection=self.selection)

    @property
    def angular_velocity(self) -> BodyAngularVelocityWrite:
        from motrix_env_core.sim.write import BodyAngularVelocityWrite

        return BodyAngularVelocityWrite(selection=self.selection)

    @property
    def kinematic_position(self) -> KinematicBodyPositionWrite:
        from motrix_env_core.sim.write import KinematicBodyPositionWrite

        return KinematicBodyPositionWrite(selection=self.selection)

    @property
    def kinematic_quaternion(self) -> KinematicBodyRotationWrite:
        from motrix_env_core.sim.write import KinematicBodyRotationWrite

        return KinematicBodyRotationWrite(selection=self.selection)
