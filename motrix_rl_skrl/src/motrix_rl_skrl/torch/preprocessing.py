# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Device-compatible SKRL running normalization without changing its algorithm."""

import gymnasium
import torch
from skrl import config
from skrl.resources.preprocessors.torch import RunningStandardScaler


class DeviceRunningStandardScaler(RunningStandardScaler):
    """Keep SKRL statistics in float32 on MPS and float64 elsewhere."""

    def __init__(
        self,
        size: int | list[int] | gymnasium.Space,
        *,
        epsilon: float = 1e-8,
        clip_threshold: float = 5.0,
        device: str | torch.device | None = None,
    ) -> None:
        device = config.torch.parse_device(device)
        if device.type == "mps":
            # SKRL allocates float64 buffers in its constructor. Convert on CPU
            # before moving them to MPS, which cannot allocate float64 tensors.
            super().__init__(size, epsilon=epsilon, clip_threshold=clip_threshold, device="cpu")
            self.float().to(device)
            self.device = device
        else:
            super().__init__(size, epsilon=epsilon, clip_threshold=clip_threshold, device=device)
