# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time site selections and declarations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection._names import _resolve_engine_names, _resolve_names

if TYPE_CHECKING:
    from motrix_env_core.sim.read import SitePositionQuery, SiteQuaternionQuery


@dataclass(frozen=True)
class SiteSelector:
    """Select one scene entity's sites using JointSelector ordering rules.

    Names and patterns address entity-local site keys; resolution returns the
    corresponding engine site names. Explicit ``entity=None`` requires exact
    engine names; discovery and patterns are not supported in this mode.
    """

    entity: str | None = "robot"
    names: tuple[str, ...] | None = None
    patterns: tuple[str, ...] | None = None
    preserve_order: bool = False

    @property
    def position(self) -> SitePositionQuery:
        """Declare world positions in selected site order."""
        from motrix_env_core.sim.read import SitePositionQuery

        return SitePositionQuery(selection=self)

    @property
    def quaternion(self) -> SiteQuaternionQuery:
        """Declare world xyzw quaternions in selected site order."""
        from motrix_env_core.sim.read import SiteQuaternionQuery

        return SiteQuaternionQuery(selection=self)

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> tuple[str, ...]:
        if self.entity is None:
            return _resolve_engine_names(self.names, self.patterns, context=context)
        try:
            sites = entity_map.entities[self.entity].sites
        except KeyError as error:
            raise ValueError(f"{context}: unknown entity {self.entity!r}.") from error
        names = _resolve_names(tuple(sites), self.names, self.patterns, self.preserve_order, context=context)
        return tuple(sites[name] for name in names)
