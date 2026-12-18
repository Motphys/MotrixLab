# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Environment-local data shared by manager terms without scheduling hooks."""

from __future__ import annotations

import abc
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.kernel_data.data import validate_kernel_data

if TYPE_CHECKING:
    from motrix_env_core.manager.context import BuildContext


@dataclass(frozen=True, slots=True)
class SharedData:
    """Base for frozen task dataclasses whose tensor storage is shared across terms."""

    def slice_rows(self, env_ids: torch.Tensor) -> SharedData:
        """Return a read-only row-aligned view for sparse observations.

        Subclasses containing per-environment tensors should override this
        method explicitly; the default keeps all fields unchanged.
        """
        return self


@configclass(kw_only=True)
class SharedDataCfg(abc.ABC):
    """Create fresh storage once per environment, before commands are built."""

    @abc.abstractmethod
    def __call__(self, ctx: BuildContext) -> torch.Tensor | SharedData:
        """Return one tensor or a structured kernel-data value owned by this environment."""


def build_shared_data(
    configs: Mapping[str, SharedDataCfg], ctx: BuildContext
) -> Mapping[str, torch.Tensor | SharedData]:
    """Publish only the complete mapping. Consumers borrow the original tensors."""
    values: dict[str, torch.Tensor | SharedData] = {}
    for name, cfg in configs.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Shared data names must be non-empty strings.")
        value = cfg(ctx)
        if isinstance(value, SharedData):
            validate_kernel_data(value, context=f"shared.{name}")
        elif not isinstance(value, torch.Tensor):
            raise TypeError(f"shared.{name} must return a Tensor or SharedData, got {type(value).__name__}.")
        values[name] = value
    return MappingProxyType(values)
