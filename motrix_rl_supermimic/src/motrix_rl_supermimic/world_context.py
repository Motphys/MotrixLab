# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Task-owned named context capture and affine world-model normalization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import isfinite

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.sim.read import SimDataQuery


@dataclass(frozen=True)
class WorldContextTerm:
    size: int
    function: Callable[..., None]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    # Capture parameter names map to their simulator queries; tensors remain
    # per-execution inputs rather than persistent term constants.
    sim_queries: Mapping[str, SimDataQuery] = field(default_factory=dict)
    # Episode-only metadata (e.g. terrain IDs or sensor calibration) stays in
    # replay for imagined heads and dynamics probes without entering the WM MLP raw.
    dynamics: bool = True


@configclass
class WorldContextTermCfg(ABC):
    @abstractmethod
    def __call__(self, ctx: BuildContext) -> WorldContextTerm:
        raise NotImplementedError


class WorldContext:
    """Ordered context terms with fixed affine normalization, including no terms.

    Normalization tensors are built on Torch's current default device in float32,
    alongside the task that owns this context. Capture dispatches into named
    trailing-dimension slices without changing leading batch dimensions.
    """

    def __init__(self, terms: Mapping[str, WorldContextTerm]) -> None:
        self.terms = dict(terms)
        self.slices: dict[str, slice] = {}
        self.size = 0
        centers: list[float] = []
        scales: list[float] = []
        dynamics_cols: list[int] = []
        for name, term in self.terms.items():
            if term.size <= 0:
                raise ValueError(f"World context term {name!r} requires a positive size")
            if len(term.center) != term.size or len(term.scale) != term.size:
                raise ValueError(f"World context term {name!r} center and scale lengths must equal its size")
            if not all(isfinite(value) for value in term.center):
                raise ValueError(f"World context term {name!r} requires finite center values")
            if not all(isfinite(value) and value > 0 for value in term.scale):
                raise ValueError(f"World context term {name!r} requires finite positive scale values")
            span = slice(self.size, self.size + term.size)
            self.slices[name] = span
            if term.dynamics:
                dynamics_cols.extend(range(span.start, span.stop))
            self.size += term.size
            centers.extend(term.center)
            scales.extend(term.scale)
        self.dynamics_size = len(dynamics_cols)
        self.dynamics_indices: tuple[int, ...] | None = (
            None if self.dynamics_size == self.size else tuple(dynamics_cols)
        )
        self.center = torch.tensor(centers, dtype=torch.float32)
        self.scale = torch.tensor(scales, dtype=torch.float32)

    def capture(
        self, ctx: ManagerContext, out: torch.Tensor, *, sim_states: Mapping[SimDataQuery, torch.Tensor]
    ) -> None:
        for name, term in self.terms.items():
            inputs = {parameter: sim_states[key] for parameter, key in term.sim_queries.items()}
            term.function(ctx, out[..., self.slices[name]], **inputs)

    def normalize(self, value: torch.Tensor) -> torch.Tensor:
        return (value - self.center) / self.scale
