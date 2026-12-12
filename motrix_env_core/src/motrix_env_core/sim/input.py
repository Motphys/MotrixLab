# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Declared build-time model metadata and shared constant tensor inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from motrix_env_core.sim.model import SimModel, SimModelDeclaration
from motrix_env_core.sim.selection.joint import JointSelector


@dataclass(frozen=True, init=False)
class JointValuesBinding(SimModelDeclaration[torch.Tensor]):
    """Snapshot named scalar values and bind them to a selected joint axis.

    Keys are entity-local joint names, before scene prefix/suffix decoration.
    Extra mapping entries are allowed; every selected joint must be present.
    Values may be negative: their application-specific constraints belong to
    the consuming term's configuration.
    """

    selection: JointSelector
    values: tuple[tuple[str, float], ...]

    def __init__(self, *, values: Mapping[str, float], selection: JointSelector = JointSelector()) -> None:
        # Frozen declaration initialization: snapshot caller-owned mappings once
        # so hashing and equality never depend on later dictionary mutations.
        object.__setattr__(self, "selection", selection)
        object.__setattr__(self, "values", tuple(sorted((name, float(value)) for name, value in values.items())))

    def resolve(self, model: SimModel, *, context: str) -> torch.Tensor:
        names = self.selection.resolve_local_names(model.entity_map, context=context)
        values = dict(self.values)
        missing = tuple(name for name in names if name not in values)
        if missing:
            raise KeyError(f"{context}: joint values must cover all selected joints; missing={missing}")
        return torch.tensor(
            [values[name] for name in names],
            dtype=torch.float32,
            device="cpu",
        )
