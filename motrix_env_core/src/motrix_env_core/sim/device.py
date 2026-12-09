# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext

import torch


@contextmanager
def _cuda_device_context(device: torch.device) -> Iterator[None]:
    with torch.cuda.device(device), device:
        yield


def sim_device_context(device: torch.device) -> AbstractContextManager[object]:
    """Place tensor factories and CUDA streams on the execution role's simulation device."""
    active = torch.get_default_device()
    if device.type == "cuda":
        if device.index is None:
            device = active if active.type == "cuda" else torch.device("cuda", torch.cuda.current_device())
        if device.index != torch.cuda.current_device():
            return _cuda_device_context(device)
    return nullcontext() if active == device else device
