# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time link selections and declarations."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection._names import _resolve_engine_names, _resolve_names

if TYPE_CHECKING:
    from motrix_env_core.sim import read
    from motrix_env_core.sim.model import LinkCenterOfMassQuery, LinkInertiaQuery, LinkMassQuery
    from motrix_env_core.sim.read import (
        LinkAngularVelocityQuery,
        LinkLinearVelocityQuery,
        LinkNetContactForceQuery,
        LinkPositionQuery,
        LinkQuaternionQuery,
    )
    from motrix_env_core.sim.write import (
        LinkComWrite,
        LinkExternalWrenchWrite,
        LinkMassWrite,
        LinkPrincipalAxesWrite,
        LinkPrincipalMomentsWrite,
    )

_EXCLUDE_REGEX_META = set(r".*+?[]{}()\|^$")


def _apply_name_excludes(names: tuple[str, ...], excludes: tuple[str, ...], *, context: str) -> tuple[str, ...]:
    """Filter resolved names: entries with regex metacharacters match via search, others are exact."""
    if not excludes:
        return names
    patterns: list[re.Pattern[str]] = []
    exact: set[str] = set()
    for entry in excludes:
        if any(char in _EXCLUDE_REGEX_META for char in entry):
            try:
                patterns.append(re.compile(entry))
            except re.error as error:
                raise ValueError(f"{context}: invalid exclude regex {entry!r}: {error}.") from error
        else:
            exact.add(entry)
    remaining = tuple(name for name in names if name not in exact and not any(p.search(name) for p in patterns))
    if not remaining:
        raise ValueError(f"{context}: exclude filters removed every selected name.")
    return remaining


@dataclass(frozen=True)
class LinkSelectorBase(ABC):
    """Shared link signals; concrete selectors determine single or collection targets."""

    @abstractmethod
    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> str | tuple[str, ...]:
        """Resolve the immutable target; tuples always retain the link axis."""

    @property
    def position(self) -> LinkPositionQuery:
        from motrix_env_core.sim.read import LinkPositionQuery

        return LinkPositionQuery(selection=self)

    @property
    def quaternion(self) -> LinkQuaternionQuery:
        from motrix_env_core.sim.read import LinkQuaternionQuery

        return LinkQuaternionQuery(selection=self)

    @property
    def linear_velocity(self) -> LinkLinearVelocityQuery:
        from motrix_env_core.sim.read import LinkLinearVelocityQuery

        return LinkLinearVelocityQuery(selection=self)

    @property
    def angular_velocity(self) -> LinkAngularVelocityQuery:
        from motrix_env_core.sim.read import LinkAngularVelocityQuery

        return LinkAngularVelocityQuery(selection=self)

    @property
    def net_contact_force(self) -> LinkNetContactForceQuery:
        """Declare net contact forces in selected order, shape ``(rows, links, 6)``."""
        from motrix_env_core.sim.read import LinkNetContactForceQuery

        return LinkNetContactForceQuery(selection=self)


@dataclass(frozen=True)
class LinkSelector(LinkSelectorBase):
    """Select entity-local link keys using JointSelector ordering.

    ``names`` declares the targets: a ``str`` selects exactly one link and
    resolves to a scalar engine name without a link axis; a tuple selects a
    collection and retains the link axis even for a single entry. Explicit
    ``entity=None`` requires literal engine ``names``; engine targets are
    validated by backend compilation, and scene-wide link discovery and
    engine-name patterns are not supported in this mode. ``exclude`` filters
    the resolved names: entries containing regex metacharacters match as
    regex, others are exact names.
    """

    entity: str | None = "robot"
    names: tuple[str, ...] | str | None = None
    patterns: tuple[str, ...] | None = None
    exclude: tuple[str, ...] = ()
    preserve_order: bool = False

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> str | tuple[str, ...]:
        """Resolve without mutation; invalid declarations raise contextual ValueError."""
        scalar = isinstance(self.names, str)
        names = (self.names,) if scalar else self.names
        if self.entity is None:
            targets = _resolve_engine_names(names, self.patterns, context=context)
            targets = _apply_name_excludes(targets, self.exclude, context=context)
        else:
            try:
                links = entity_map.entities[self.entity].links
            except KeyError as error:
                raise ValueError(f"{context}: unknown entity {self.entity!r}.") from error
            names = _resolve_names(tuple(links), names, self.patterns, self.preserve_order, context=context)
            names = _apply_name_excludes(names, self.exclude, context=context)
            targets = tuple(links[name] for name in names)
        return targets[0] if scalar else targets

    @property
    def write(self) -> LinkWriteAccessor:
        """Create write declarations for this selection."""
        return LinkWriteAccessor(self)

    @property
    def default_inertia(self) -> LinkInertiaQuery:
        """Declare nominal inertia values in selected order."""
        from motrix_env_core.sim.model import LinkInertiaQuery

        return LinkInertiaQuery(selection=self)

    @property
    def default_mass(self) -> LinkMassQuery:
        """Declare nominal link mass in selected order."""
        from motrix_env_core.sim.model import LinkMassQuery

        return LinkMassQuery(selection=self)

    @property
    def mass(self) -> read.LinkMassQuery:
        """Read effective per-world link mass, including overrides."""
        from motrix_env_core.sim import read

        return read.LinkMassQuery(selection=self)

    @property
    def default_center_of_mass(self) -> LinkCenterOfMassQuery:
        """Declare nominal link center of mass in selected order."""
        from motrix_env_core.sim.model import LinkCenterOfMassQuery

        return LinkCenterOfMassQuery(selection=self)

    @property
    def center_of_mass(self) -> read.LinkCenterOfMassQuery:
        """Read effective per-world link center of mass, including overrides."""
        from motrix_env_core.sim import read

        return read.LinkCenterOfMassQuery(selection=self)

    @property
    def principal_moments(self) -> read.LinkPrincipalMomentsQuery:
        """Read principal moments in stored order about the effective COM."""
        from motrix_env_core.sim import read

        return read.LinkPrincipalMomentsQuery(selection=self)

    @property
    def principal_axes(self) -> read.LinkPrincipalAxesQuery:
        """Read principal-to-link xyzw quaternions in stored sign."""
        from motrix_env_core.sim import read

        return read.LinkPrincipalAxesQuery(selection=self)

    @property
    def inertia(self) -> read.LinkInertiaQuery:
        """Read effective per-world link inertia, including overrides."""
        from motrix_env_core.sim import read

        return read.LinkInertiaQuery(selection=self)


@dataclass(frozen=True)
class RootLinkSelector(LinkSelectorBase):
    """Select an entity's configured root, without a link axis."""

    entity: str = "robot"

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> str:
        try:
            return entity_map.root_links[self.entity]
        except KeyError as error:
            raise ValueError(f"{context}: unknown entity {self.entity!r}.") from error


@dataclass(frozen=True)
class LinkWriteAccessor:
    """Declaration-only writes for selected links."""

    selection: LinkSelector

    @property
    def external_wrench(self) -> LinkExternalWrenchWrite:
        """World force and torque about the effective COM, held until replaced or reset."""
        from motrix_env_core.sim.write import LinkExternalWrenchWrite

        return LinkExternalWrenchWrite(selection=self.selection)

    @property
    def mass(self) -> LinkMassWrite:
        from motrix_env_core.sim.write import LinkMassWrite

        return LinkMassWrite(selection=self.selection)

    @property
    def center_of_mass(self) -> LinkComWrite:
        from motrix_env_core.sim.write import LinkComWrite

        return LinkComWrite(selection=self.selection)

    @property
    def principal_moments(self) -> LinkPrincipalMomentsWrite:
        from motrix_env_core.sim.write import LinkPrincipalMomentsWrite

        return LinkPrincipalMomentsWrite(selection=self.selection)

    @property
    def principal_axes(self) -> LinkPrincipalAxesWrite:
        from motrix_env_core.sim.write import LinkPrincipalAxesWrite

        return LinkPrincipalAxesWrite(selection=self.selection)
