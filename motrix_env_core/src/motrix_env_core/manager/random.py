# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Explicit, compile-friendly access to the default Torch random stream."""

import torch


class RandomSource:
    """Select the default Torch random stream for a runtime device.

    The training entry point seeds Torch. Instances share the default stream
    on each device; draws from other consumers can change subsequent results.
    """

    def __init__(self, device: torch.device | None = None) -> None:
        self._device = device

    def uniform(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Draw from the runtime device unless an explicit device is supplied."""
        return torch.rand(shape, dtype=dtype, device=self._device if device is None else device)

    def uniform_like(self, value: torch.Tensor) -> torch.Tensor:
        return torch.rand_like(value)
