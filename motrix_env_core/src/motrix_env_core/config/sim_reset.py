# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
from typing import TYPE_CHECKING

from motrix_env_core.config.decorate import configclass
from motrix_env_core.config.manager import manager_group_to_dict

if TYPE_CHECKING:
    from motrix_env_core.manager.sim_reset import ResetTerm


@configclass(kw_only=True)
class ResetTermCfg(abc.ABC):
    """Configuration that creates one reset dispatch descriptor."""

    @abc.abstractmethod
    def __call__(self, ctx) -> ResetTerm:
        """Assemble the concrete reset dispatch descriptor."""


@configclass
class ManagerResetCfg:
    """Typed declaration group for one environment's reset terms."""

    def to_dict(self) -> dict[str, ResetTermCfg]:
        """Return reset term configs keyed by their declaration names."""
        return manager_group_to_dict(self, ManagerResetCfg, ResetTermCfg, label="reset term")


__all__ = ["ManagerResetCfg", "ResetTermCfg"]
