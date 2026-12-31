# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Environment preparation shared by benchmark measurements.

Runtime imports are deliberately lazy so workers can apply NUMA placement first.
"""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial
from typing import TYPE_CHECKING

from motrix_bench import PreparedCase

if TYPE_CHECKING:
    from motrix_env_core.control import ControlLoop

    from .env import EnvStepConfig


def load_runtime():
    from motrix_rl.cpu_scheduling import apply_default_wait_policy

    apply_default_wait_policy()
    import torch

    from motrix_env_core import registry

    return torch, registry


def prepare_case(config: EnvStepConfig, num_envs: int) -> tuple[object, PreparedCase]:
    """Create one environment and its standard :class:`PreparedCase`."""
    torch, registry = load_runtime()
    name = config.env_name
    torch.manual_seed(config.seed)
    with ExitStack() as stack:
        env = registry.make(name, sim=config.sim_backend, mode=config.mode, num_envs=num_envs, seed=config.seed)
        stack.enter_context(env.device_context())
        stack.callback(close_env, env)
        actual_num_envs = int(env.num_envs)
        if actual_num_envs != num_envs:
            raise ValueError(f"Environment {name!r} created {actual_num_envs} environments, requested {num_envs}.")
        space = env.action_space
        shape = (actual_num_envs, *space.shape)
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
        from motrix_rl.cpu_scheduling import CpuSchedulingSession, get_configured_placement

        scheduling = CpuSchedulingSession(get_configured_placement())
        stack.callback(scheduling.close)
        if scheduling.enabled:
            env.step(actions)
            env.reset(torch.tensor([0]))
            scheduling.activate()

        synchronize = partial(torch.cuda.synchronize, env.device) if env.device.type == "cuda" else None
        case = PreparedCase(
            step=lambda: env.step(actions),
            synchronize=synchronize,
            items_per_step=float(actual_num_envs),
            unit="env steps",
        )
        case.close = stack.pop_all().close
        return env, case


def close_env(env) -> None:
    close = getattr(env, "close", None)
    if close is not None:
        close()


def prepare_control_case(loop: ControlLoop) -> PreparedCase:
    """Measure input selection, control and simulation in the caller's device context.

    The caller owns the environment. Only loop.step runs in the timed region.
    """
    import torch

    loop.reset()
    device = loop.env.device
    return PreparedCase(
        step=loop.step,
        synchronize=partial(torch.cuda.synchronize, device) if device.type == "cuda" else None,
        items_per_step=float(loop.env.num_envs),
        unit="control steps",
    )
