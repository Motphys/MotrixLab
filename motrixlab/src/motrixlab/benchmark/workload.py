# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Environment preparation shared by benchmark measurements.

Runtime imports are deliberately lazy so workers can apply NUMA placement first.
"""

from __future__ import annotations

import os
from functools import partial
from typing import TYPE_CHECKING

from motrix_bench import PreparedCase

if TYPE_CHECKING:
    from .env import EnvStepConfig


def load_runtime():
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")
    import torch

    from motrix_env_core import registry

    return torch, registry


def prepare_case(config: EnvStepConfig, num_envs: int) -> tuple[object, PreparedCase]:
    """Create one environment and its standard :class:`PreparedCase`."""
    torch, registry = load_runtime()
    torch.manual_seed(config.seed)
    name = config.env_name
    env = registry.make(
        name,
        mode=config.mode,
        num_envs=num_envs,
        seed=config.seed,
        sim=config.sim_backend,
    )
    try:
        actual_num_envs = int(env.num_envs)
        if actual_num_envs != num_envs:
            raise ValueError(f"Environment {name!r} created {actual_num_envs} environments, requested {num_envs}.")
        space = env.action_space
        shape = (actual_num_envs, *space.shape)
        with env.device:
            low = torch.as_tensor(space.low)
            if config.zero_actions:
                actions = torch.zeros(shape, dtype=low.dtype)
            else:
                high = torch.as_tensor(space.high)
                low = torch.where(torch.isfinite(low), low, -1.0)
                high = torch.where(torch.isfinite(high), high, 1.0)
                generator = torch.Generator(device=env.device).manual_seed(config.seed)
                draws = torch.rand(shape, dtype=torch.float64, generator=generator)
                actions = (draws * (high.to(draws.dtype) - low) + low).to(dtype=low.dtype)
        synchronize = partial(torch.cuda.synchronize, env.device) if env.device.type == "cuda" else None
        case = PreparedCase(
            step=lambda: env.step(actions),
            close=lambda: close_env(env),
            synchronize=synchronize,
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
