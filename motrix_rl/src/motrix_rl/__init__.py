# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Public RL contracts, loaded lazily to allow pre-runtime CPU configuration."""

import os
from importlib import import_module
from typing import TYPE_CHECKING, Any

# Spawn imports package modules before worker.run; restore inherited startup
# policy here, while this initializer is still runtime-free.
from motrix_rl.cpu_scheduling import initialize_cpu_scheduling

if os.environ.get("MOTRIX_CPU_PLACEMENT_ROLE") == "collector":
    initialize_cpu_scheduling(role="collector")

if TYPE_CHECKING:
    from .contracts import AgentProvider, AgentRegistration, RlFramework, TrainerBase, TrainerContext, TrainerHandle
    from .frameworks import register_framework

__all__ = [
    "AgentProvider",
    "AgentRegistration",
    "RlFramework",
    "TrainerBase",
    "TrainerContext",
    "TrainerHandle",
    "register_framework",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(".frameworks" if name == "register_framework" else ".contracts", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
