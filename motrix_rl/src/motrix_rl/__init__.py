# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Public RL contracts and pre-runtime worker CPU initialization."""

import os

# Spawn imports package modules before worker.run; restore inherited startup
# policy here, while this initializer is still runtime-free.
from motrix_rl.cpu_scheduling import CpuSchedulingCfg, initialize_cpu_scheduling

if "MOTRIX_WORKER_CPU_SCHEDULING" in os.environ:
    initialize_cpu_scheduling(CpuSchedulingCfg(placement=os.environ["MOTRIX_WORKER_CPU_SCHEDULING"]))

from motrix_rl.contracts import (  # noqa: E402 -- initialize CPU policy before runtime consumers
    AgentProvider,
    AgentRegistration,
    RlFramework,
    TrainerBase,
    TrainerContext,
    TrainerHandle,
)
from motrix_rl.frameworks import register_framework  # noqa: E402

__all__ = [
    "AgentProvider",
    "AgentRegistration",
    "RlFramework",
    "TrainerBase",
    "TrainerContext",
    "TrainerHandle",
    "register_framework",
]
