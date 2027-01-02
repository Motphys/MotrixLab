# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Optional MotrixSim source rollout for a deployment artifact."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from motrix_deploy.artifact import read_artifact
from motrix_deploy.policy import OnnxPolicy
from motrix_env_core.registry import EnvBuildSpec
from motrix_rl.contracts import require_rl_env
from motrix_rl.deploy.api import SourceRolloutResult


def validate_motrixsim_source_rollout(
    artifact_path: str | Path,
    *,
    env_spec: EnvBuildSpec,
    steps: int,
    seed: int,
) -> SourceRolloutResult:
    """Run an exported policy in a caller-prepared source environment.

    The caller owns backend selection, playback configuration and task inputs
    through ``env_spec``; this runner only constructs and steps the environment.
    """
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    require_rl_env("deployment source rollout", env_spec.env_cls)
    artifact = read_artifact(artifact_path)
    policy = OnnxPolicy(artifact.policy_path, artifact.manifest.policy.input, artifact.manifest.policy.output)
    env = env_spec.make(num_envs=1, seed=seed, headless=True)
    with env.device_context():
        state = env.reset()
        observation = np.asarray(state.obs.policy[0].cpu(), dtype=np.float32)
        reset_observation = observation.tolist()
        first_outputs: list[list[float]] = []
        trace = hashlib.sha256()
        completed = 0
        exit_reason = "completed"
        for _ in range(steps):
            action = policy.infer(observation)
            if len(first_outputs) < 4:
                first_outputs.append(action.tolist())
            trace.update(observation.tobytes(order="C"))
            trace.update(action.tobytes(order="C"))
            # Copy the deployment policy's read-only output before handing it to the environment.
            state = env.step(torch.tensor(action[None, :]))
            completed += 1
            if bool(state.terminated[0]):
                exit_reason = "terminated"
                break
            observation = np.asarray(state.obs.policy[0].cpu(), dtype=np.float32)
            if not np.isfinite(observation).all():
                exit_reason = "invalid_observation"
                break
        return SourceRolloutResult(
            success=exit_reason == "completed" and completed == steps,
            completed_steps=completed,
            exit_reason=exit_reason,
            reset_observation=reset_observation,
            first_policy_outputs=first_outputs,
            trace_sha256=trace.hexdigest(),
        )
