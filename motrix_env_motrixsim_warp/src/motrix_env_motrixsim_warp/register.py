# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Register the optional MotrixSim Warp backend without loading the SDK."""

from importlib.util import find_spec

from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.registry import register_sim_backend


def _warp_backend() -> type[SimBackend]:
    if find_spec("motrixsim.gpu") is None:
        raise ImportError("The motrixsim-warp backend requires the MotrixSim GPU SDK on a supported platform.")
    from motrix_env_motrixsim_warp.runtime import MotrixSimWarpBackend

    return MotrixSimWarpBackend


def register() -> None:
    register_sim_backend("motrixsim-warp", _warp_backend)
