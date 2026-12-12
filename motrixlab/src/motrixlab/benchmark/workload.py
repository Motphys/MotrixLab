# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Environment preparation shared by benchmark measurements.

Runtime imports are deliberately lazy so workers can apply NUMA placement first.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from motrix_bench import PreparedCase

if TYPE_CHECKING:
    from .env import EnvStepConfig


def load_runtime():
    # Briefly spin between small compiled OpenMP loops, then sleep rather
    # than competing indefinitely with the simulator's worker pool. Explicit
    # waiting policies take precedence, including PASSIVE's immediate sleep.
    if "OMP_WAIT_POLICY" not in os.environ:
        os.environ.setdefault("GOMP_SPINCOUNT", "10000")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    import torch

    from motrix_env_core import registry

    return torch, registry


def prepare_case(config: EnvStepConfig, num_envs: int) -> tuple[object, PreparedCase]:
    """Create one environment and its standard :class:`PreparedCase`."""
    torch, registry = load_runtime()
    name = config.env_name
    kwargs = {"mode": config.mode, "num_envs": num_envs}
    if config.sim_backend is not None:
        kwargs["sim"] = config.sim_backend
    env = registry.make(name, **kwargs)
    try:
        actual_num_envs = int(env.num_envs)
        if actual_num_envs != num_envs:
            raise ValueError(f"Environment {name!r} created {actual_num_envs} environments, requested {num_envs}.")
        space = env.action_space
        shape = (actual_num_envs, *space.shape)
        low = torch.as_tensor(space.low, device="cpu")
        if config.zero_actions:
            actions = low.new_zeros(shape)
        else:
            high = torch.as_tensor(space.high, device=low.device)
            low = torch.where(torch.isfinite(low), low, -1.0)
            high = torch.where(torch.isfinite(high), high, 1.0)
            generator = torch.Generator(device=low.device).manual_seed(config.seed)
            draws = torch.rand(shape, dtype=torch.float64, generator=generator, device=low.device)
            actions = (draws * (high.to(draws.dtype) - low) + low).to(dtype=low.dtype)
        case = PreparedCase(
            step=lambda: env.step(actions),
            close=lambda: close_env(env),
            items_per_step=float(actual_num_envs),
            unit="env steps",
        )
        return env, case
    except BaseException:
        close_env(env)
        raise


def close_env(env) -> None:
    close = getattr(env, "close", None)
    if close is not None:
        close()
