# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time sensor selections and declarations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection._names import _resolve_engine_names, _resolve_names

if TYPE_CHECKING:
    from motrix_env_core.sim.read import SensorValuesQuery


@dataclass(frozen=True)
class SensorSelector:
    """Select engine sensors by exact names or full-match regexes.

    ``names`` declares the targets: a ``str`` selects exactly one sensor and
    resolves to a scalar engine name; a tuple selects a collection retaining
    the declared order. Patterns match engine names from the compiled sensor
    inventory and return a collection in model order, or pattern-group order
    with ``preserve_order=True``. Each pattern must match without overlaps.
    Exact-name selection remains independent of inventory discovery.
    """

    names: tuple[str, ...] | str | None = None
    patterns: tuple[str, ...] | None = None
    preserve_order: bool = False

    @property
    def values(self) -> SensorValuesQuery:
        """Declare concatenated channels in selected sensor order."""
        from motrix_env_core.sim.read import SensorValuesQuery

        return SensorValuesQuery(selection=self)

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> str | tuple[str, ...]:
        if self.patterns is not None:
            names = (self.names,) if isinstance(self.names, str) else self.names
            return _resolve_names(entity_map.sensor_names, names, self.patterns, self.preserve_order, context=context)
        if isinstance(self.names, str):
            return _resolve_engine_names((self.names,), None, context=context)[0]
        return _resolve_engine_names(self.names, None, context=context)
