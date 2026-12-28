# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Validate world selections at the simulator boundary."""

import numpy as np
import torch


def validate_env_ids(env_ids: torch.Tensor) -> None:
    if not isinstance(env_ids, torch.Tensor) or env_ids.ndim != 1 or env_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("Simulator env_ids must be a one-dimensional integer tensor.")


def checked_host_rows(env_ids: torch.Tensor, num_worlds: int, *, unique: bool = True) -> np.ndarray:
    validate_env_ids(env_ids)
    rows = env_ids.detach().cpu().contiguous().to(torch.int64).numpy()
    if np.any(rows < 0) or np.any(rows >= num_worlds):
        raise IndexError("Simulator env_ids are out of range.")
    if unique and np.unique(rows).size != rows.size:
        raise ValueError("Simulator env_ids must not contain duplicates.")
    return rows
