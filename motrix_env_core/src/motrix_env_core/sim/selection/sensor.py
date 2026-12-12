# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time sensor selections and declarations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection._names import _resolve_engine_names

if TYPE_CHECKING:
    from motrix_env_core.sim.read import SensorValuesQuery


@dataclass(frozen=True)
class SensorSelector:
    """Select exact engine sensors in declared order for concatenated values.

    ``names`` declares the targets: a ``str`` selects exactly one sensor and
    resolves to a scalar engine name; a tuple selects a collection retaining
    the declared order.
    """

    names: tuple[str, ...] | str

    @property
    def values(self) -> SensorValuesQuery:
        """Declare concatenated channels in selected sensor order."""
        from motrix_env_core.sim.read import SensorValuesQuery

        return SensorValuesQuery(selection=self)

    def resolve(self, entity_map: SceneEntityMap, *, context: str = "selection") -> str | tuple[str, ...]:
        if isinstance(self.names, str):
            return _resolve_engine_names((self.names,), None, context=context)[0]
        return _resolve_engine_names(self.names, None, context=context)
