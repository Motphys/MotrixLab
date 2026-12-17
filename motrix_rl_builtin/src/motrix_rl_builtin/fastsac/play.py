# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from contextlib import closing

import torch

from motrix_env_core.registry import EnvBuildSpec
from motrix_env_core.sim.device import execution_device_context
from motrix_rl.contracts import TrainerContext
from motrix_rl.device import index_cuda_device, resolve_training_device
from motrix_rl_builtin.fastsac.agent import FastSacAgent
from motrix_rl_builtin.fastsac.config import FastSacCfg
from motrix_rl_builtin.fastsac.wrap import FastSacEnvWrap


def play_policy(
    spec: EnvBuildSpec,
    context: TrainerContext[FastSacCfg],
    make_agent: Callable[[FastSacEnvWrap], FastSacAgent],
    policy: str,
) -> None:
    # Resolve an unindexed policy override before the simulator binds its own card.
    requested = context.rl_cfg.device
    requested_device = index_cuda_device(torch.device(requested)) if requested else None
    render = context.render
    raw = spec.make(
        num_envs=context.play_num_envs,
        mode="play",
        seed=context.seed,
        headless=render.headless if render else False,
        record=render.record if render else None,
    )
    with raw.device_context():
        device = resolve_training_device(raw.device, requested_device)
        with closing(FastSacEnvWrap(raw, device, render)) as env:
            obs, _ = env.reset()
            with execution_device_context(env.device):
                agent = make_agent(env)
                agent.load_state_dict(
                    torch.load(policy, map_location=agent.device, weights_only=False), load_optimizers=False
                )
                agent.actor.eval()
                agent.obs_normalizer.eval()

            while True:
                with execution_device_context(env.device):
                    actions = agent.act(obs, deterministic=True)
                obs = env.step(actions).obs
                if env.render() is False:
                    break
