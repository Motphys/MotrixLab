# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Entry-point registration for the ``motrix_env.sim_backends`` group.

Importing this module must stay cheap: factories are lazy so registry
discovery never imports the native simulator.
"""

from importlib.util import find_spec

from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.registry import register_sim_backend


def _cpu_backend() -> type[SimBackend]:
    from motrix_env_motrixsim.runtime import MotrixSimBackend

    return MotrixSimBackend


def _warp_backend() -> type[SimBackend]:
    if find_spec("motrixsim.gpu") is None:
        raise ImportError("The MotrixSim Warp backend requires motrix-env-motrixsim[gpu]")
    from motrix_env_motrixsim.warp_runtime import MotrixSimWarpBackend

    return MotrixSimWarpBackend


def register() -> None:
    """Register the MotrixSim backend as the default simulator."""
    register_sim_backend("motrixsim", _cpu_backend, default=True)
    register_sim_backend("motrixsim", _warp_backend, device="cuda")


__all__ = ["register"]
