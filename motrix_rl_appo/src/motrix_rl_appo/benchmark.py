# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Measure real APPO rollout collection without learner or transport overhead."""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace

from motrix_bench.execution import worker_execution

from motrix_bench import BenchmarkConfig, BenchmarkResult, BenchmarkSpec, PreparedCase, run_case
from motrix_rl_appo.config import AppoCfg

_BENCH_NAME = "appo.collector.step"


@dataclass(frozen=True, slots=True)
class AppoCollectorConfig(BenchmarkConfig):
    """One measurement sample is a complete rollout chunk, not an env step."""

    env_name: str = field(kw_only=True)
    num_envs: tuple[int, ...] = field(kw_only=True)
    rollout_steps: int = 40
    device: str = "cpu"
    storage_device: str | None = None
    seed: int = 20260808
    sim_backend: str | None = None

    def __post_init__(self) -> None:
        BenchmarkConfig.__post_init__(self)
        if not self.env_name.strip():
            raise ValueError("env_name must not be empty")
        if not self.num_envs or any(count < 1 for count in self.num_envs):
            raise ValueError("num_envs requires positive batch sizes")
        if self.rollout_steps < 1:
            raise ValueError("rollout_steps must be positive")
        for device in (self.device, self.storage_device):
            if device is not None and re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device) is None:
                raise ValueError("device and storage_device must be cpu, cuda or cuda:<index>")


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env", required=True, help="Registered environment name (train configuration).")
    parser.add_argument("--num-envs", type=int, nargs="+", default=[2048], help="Environment batch sizes.")
    parser.add_argument("--steps", type=int, default=100, help="Timed rollout chunks, not individual env steps.")
    parser.add_argument("--warmup", type=int, default=10, help="Untimed rollout chunks.")
    parser.add_argument("--rollout-steps", type=int, default=40, help="Environment steps per rollout chunk.")
    parser.add_argument("--device", default="cpu", help="Policy/critic device: cpu, cuda or cuda:<index>.")
    parser.add_argument("--storage-device", help="Rollout storage device; defaults to --device.")
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--sim-backend", help="Optional simulator backend override.")


def build_config(args: argparse.Namespace) -> AppoCollectorConfig:
    return AppoCollectorConfig(
        steps=args.steps,
        warmup=args.warmup,
        env_name=args.env,
        num_envs=tuple(args.num_envs),
        rollout_steps=args.rollout_steps,
        device=args.device,
        storage_device=args.storage_device,
        seed=args.seed,
        sim_backend=args.sim_backend,
    )


def prepare(config: AppoCollectorConfig) -> PreparedCase:
    """Create an initialized env and default, randomly initialized APPO networks."""
    from motrix_rl.cpu_scheduling import (
        CpuSchedulingSession,
        initialize_cpu_scheduling,
        resolve_cpu_scheduling,
    )

    placement = initialize_cpu_scheduling(resolve_cpu_scheduling())
    import gymnasium as gym
    import torch

    from motrix_env_core import registry
    from motrix_env_core.array.env import ArrayEnv
    from motrix_rl_appo.collector import ChunkCollector, collector_metadata
    from motrix_rl_appo.networks import build_actor, build_critic

    device = torch.device(config.device)
    storage_device = torch.device(config.storage_device or config.device)
    cuda_devices = {target for target in (device, storage_device) if target.type == "cuda"}
    for target in cuda_devices:
        if not torch.cuda.is_available():
            raise ValueError(f"CUDA device requested but CUDA is unavailable: {target}")
        if target.index is not None and target.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is unavailable: {target}")
    torch.manual_seed(config.seed)
    cfg = AppoCfg(rollout_steps=config.rollout_steps)
    with ExitStack() as stack:
        env = stack.enter_context(
            worker_execution(
                lambda: registry.make(
                    config.env_name,
                    mode="train",
                    num_envs=config.num_envs[0],
                    sim=config.sim_backend,
                    seed=config.seed,
                    headless=True,
                ),
                # ArrayEnv has no close contract; custom envs may provide it.
                cleanup=lambda env: getattr(env, "close", lambda: None)(),
            )
        )
        if not isinstance(env, ArrayEnv):
            raise TypeError("APPO requires a Torch ArrayEnv frontend")
        if not isinstance(env.action_space, gym.spaces.Box) or len(env.action_space.shape) != 1:
            raise TypeError("APPO requires a vector Box action space")
        if env.num_envs != config.num_envs[0]:
            raise ValueError(f"Environment created {env.num_envs} rows, requested {config.num_envs[0]}")
        env.initialize()
        dims = collector_metadata(env)
        actor = build_actor(cfg.actor, dims.obs_dim, dims.action_dim).to(device).eval()
        critic = build_critic(cfg.critic, dims.critic_dim).to(device).eval()
        collector = ChunkCollector(env, actor, critic, cfg, device, storage_device)
        env_device = env.state.obs.policy.device
        if env_device.type == "cuda":
            cuda_devices.add(env_device)

        def synchronize() -> None:
            for target in cuda_devices:
                torch.cuda.synchronize(target)

        scheduling = stack.enter_context(worker_execution(lambda: CpuSchedulingSession(placement)))
        if scheduling.enabled:
            # Initialize lazy environment kernels through the real collection
            # path while compiler children can still use the wide CPU mask.
            # This setup chunk is outside both requested warmup and measurement.
            collector.collect()
            synchronize()
            scheduling.activate()
        synchronize()
        resources = stack.pop_all()
        return PreparedCase(
            step=collector.collect,
            close=resources.close,
            synchronize=synchronize if cuda_devices else None,
            items_per_step=float(env.num_envs * cfg.rollout_steps),
            unit="transitions",
        )


def run(config: AppoCollectorConfig) -> Sequence[BenchmarkResult]:
    results = []
    for num_envs in config.num_envs:
        batch = replace(config, num_envs=(num_envs,), storage_device=config.storage_device or config.device)
        results.append(
            run_case(
                prepare(batch),
                BenchmarkConfig(config.steps, config.warmup),
                benchmark=_BENCH_NAME,
                label=f"{config.env_name} (num_envs={num_envs}, rollout_steps={config.rollout_steps})",
                config=asdict(batch),
                metadata={
                    "device": batch.device,
                    "storage_device": batch.storage_device,
                    "sample_unit": "rollout chunk",
                    "topology_setup": "one untimed setup chunk before affinity activation when topology is enabled",
                    "policy": "random untrained policy",
                    "config_source": "AppoCfg defaults; not task overrides or a trained checkpoint",
                    "effective_appo_config": asdict(AppoCfg(rollout_steps=config.rollout_steps)),
                    "scope": "policy sampling + env.step + rollout storage + timeout bootstrap + metrics",
                    "excluded": "learner, weight transport, IPC/host ring publication",
                },
            )
        )
    return results


def register() -> BenchmarkSpec[AppoCollectorConfig]:
    """Return the definition without importing Torch or simulator runtimes."""
    return BenchmarkSpec(
        _BENCH_NAME, "Benchmark one APPO collector rollout chunk.", configure, build_config, prepare, run
    )
