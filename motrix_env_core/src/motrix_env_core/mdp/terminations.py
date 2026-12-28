# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Reusable termination terms for manager-based environments."""

import torch

from motrix_env_core.manager.context import ManagerContext


def colliding_termination(ctx: ManagerContext, colliding: torch.Tensor) -> torch.Tensor:
    return colliding.any(dim=1)
