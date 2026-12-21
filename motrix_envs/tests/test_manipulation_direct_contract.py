# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the manipulation DirectEnv step pipeline.

Every manipulation Direct environment must follow the split:

- ``reset(env_ids)`` publishes the selected rows and returns the full state;
- ``compute_transition`` executes the read program exactly once at the top and
  advances task state and fills transition outputs, never obs;
- ``compute_observation`` fully rebuilds obs from the cache left by the last
  read-program execution — it must not execute reads itself and must not
  modify reward, termination, or reward terms.
"""

from collections.abc import Iterable

import numpy as np
import pytest
import torch

from motrix_env_core import registry
from motrix_env_core.array.env import ArrayEnvState, EnvObs

_MANIPULATION_ENVS = [
    "franka-lift-cube",
    "shadow-hand-repose",
    "franka-open-cabinet",
    "panda-blind-insertion",
    "rm65_insert_peg",
    "rm65-open-cabinet",
]


def _random_actions(env, rng: np.random.Generator) -> torch.Tensor:
    low, high = env.action_space.low, env.action_space.high
    finite = np.isfinite(low) & np.isfinite(high)
    shape = (env.num_envs, *env.action_space.shape)
    action = rng.uniform(-0.1, 0.1, size=shape).astype(env.action_space.dtype)
    return torch.from_numpy(np.where(finite, np.clip(action, low, high), action))


def _spy_execute(env) -> list:
    calls: list = []
    original_execute = env.sim_data.execute

    def recording_execute(env_ids=None):
        calls.append(env_ids)
        return original_execute(env_ids)

    env.sim_data.execute = recording_execute
    return calls


def _assert_finite_state(state: ArrayEnvState, num_envs: int, obs_dim: Iterable[int]) -> None:
    assert isinstance(state.obs, EnvObs)
    assert state.obs.policy.shape == (num_envs, *obs_dim)
    assert not torch.isnan(state.obs.policy).any()
    assert state.reward.shape == (num_envs,)
    assert state.terminated.shape == (num_envs,)
    assert state.truncated.shape == (num_envs,)
    assert not torch.isnan(state.reward).any()


@pytest.mark.parametrize("env_name", _MANIPULATION_ENVS)
def test_manipulation_env_step_and_auto_reset(env_name: str) -> None:
    num_envs = 2
    env = registry.make(env_name, num_envs=num_envs)
    rng = np.random.default_rng(0)

    state = None
    # Enough steps that mid-episode auto-resets (partial rows) are exercised.
    for _ in range(5):
        state = env.step(_random_actions(env, rng))
        _assert_finite_state(state, num_envs, env.observation_spec.policy.space.shape)

    assert state is not None


@pytest.mark.parametrize("env_name", _MANIPULATION_ENVS)
def test_compute_transition_executes_once_and_never_touches_obs(env_name: str) -> None:
    num_envs = 2
    env = registry.make(env_name, num_envs=num_envs)
    rng = np.random.default_rng(1)
    for _ in range(2):
        env.step(_random_actions(env, rng))

    state = env.state
    obs_before = state.obs.policy.clone()
    reward_terms_before = {key: value.clone() for key, value in state.reward_terms.items()}

    calls = _spy_execute(env)
    env.compute_transition(state)
    transitioned = state

    # Exactly one read-program execution, at the top of compute_transition.
    assert len(calls) == 1
    # Transition fills reward/terminated and leaves the observation untouched
    # (same object, same contents).
    assert transitioned.reward.shape == (num_envs,)
    assert transitioned.terminated.shape == (num_envs,)
    assert transitioned.obs is state.obs
    torch.testing.assert_close(transitioned.obs.policy, obs_before, rtol=0, atol=0)
    # Reward terms may be rebuilt, but pre-existing entries keep their shape.
    for key, value in reward_terms_before.items():
        if key in transitioned.reward_terms:
            assert transitioned.reward_terms[key].shape == value.shape


@pytest.mark.parametrize("env_name", _MANIPULATION_ENVS)
def test_compute_observation_reads_cache_without_executing(env_name: str) -> None:
    num_envs = 2
    env = registry.make(env_name, num_envs=num_envs)
    rng = np.random.default_rng(2)
    for _ in range(2):
        env.step(_random_actions(env, rng))

    state = env.state
    reward_before = state.reward.clone()
    terminated_before = state.terminated.clone()
    reward_terms_before = {key: value.clone() for key, value in state.reward_terms.items()}

    calls = _spy_execute(env)
    # Selected resets may assemble the full batch again at the same control time.
    scratch = EnvObs({name: torch.full_like(value, torch.nan) for name, value in state.obs.groups.items()})
    observed = state.replace(obs=scratch)
    rng_before = torch.get_rng_state()
    env.compute_observation(observed)
    assert torch.equal(torch.get_rng_state(), rng_before)
    torch.testing.assert_close(observed.obs.groups, state.obs.groups, rtol=0, atol=0)

    # Observation must be served purely from cache.
    assert calls == []
    obs = observed.obs.policy
    assert obs.shape == (num_envs, *env.observation_spec.policy.space.shape)
    assert not torch.isnan(obs).any()
    # Reward / termination / reward terms must not be modified by observation.
    torch.testing.assert_close(observed.reward, reward_before, rtol=0, atol=0)
    torch.testing.assert_close(observed.terminated, terminated_before, rtol=0, atol=0)
    assert observed.reward_terms is state.reward_terms
    for key, value in reward_terms_before.items():
        assert key in observed.reward_terms
        torch.testing.assert_close(observed.reward_terms[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("env_name", _MANIPULATION_ENVS)
def test_partial_reset_preserves_unselected_observations(env_name: str) -> None:
    num_envs = 2
    env = registry.make(env_name, num_envs=num_envs)
    rng = np.random.default_rng(3)
    for _ in range(2):
        env.step(_random_actions(env, rng))

    env_ids = torch.tensor([0], dtype=torch.long)
    obs_before = env.state.obs.policy.clone()

    result = env.reset(env_ids)

    assert result.episode_steps[0] == 0
    torch.testing.assert_close(result.obs.policy[1], obs_before[1], rtol=0, atol=0)


def test_rm65_open_cabinet_arm_randomization_fallbacks_use_scalar_config() -> None:
    # Regression: the per-env arm randomization buffers must not shadow the
    # scalar config fallbacks consumed by _sample_arm_delay_lag; with both
    # randomization toggles off and num_envs > 1, reset previously raised
    # TypeError converting a (num_envs,) array to a scalar (PR #59 review).
    env = registry.make("rm65-open-cabinet", num_envs=3)
    # The toggles are cached on the env at construction time; flip the cached
    # copies to exercise the scalar-fallback branches.
    env._arm_delay_lag_randomization_enabled = False
    env._arm_speed_acc_randomization_enabled = False
    env.reset()
    env.reset(torch.arange(3, dtype=torch.long))
    torch.testing.assert_close(
        env._arm_action_delay_steps_per_env,
        torch.full_like(env._arm_action_delay_steps_per_env, env._arm_action_delay_steps),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        env._arm_actuator_lag_alpha_per_env,
        torch.full_like(env._arm_actuator_lag_alpha_per_env, env._arm_actuator_lag_alpha),
        rtol=1e-7,
        atol=0,
    )
    torch.testing.assert_close(
        env._arm_max_step_per_env,
        torch.full_like(env._arm_max_step_per_env, env._arm_max_step),
        rtol=1e-7,
        atol=0,
    )
    torch.testing.assert_close(
        env._arm_max_acc_step_per_env,
        torch.full_like(env._arm_max_acc_step_per_env, env._arm_max_acc_step),
        rtol=1e-7,
        atol=0,
    )


def test_peg_time_limit_captures_owned_pre_reset_rows() -> None:
    env = registry.make("peg-insert", num_envs=3)
    env.reset()
    ids = torch.tensor([0, 2])
    env._episode_steps[ids] = env._max_episode_steps() - 1
    actions = torch.zeros(3, *env.action_space.shape)
    state = env.step(actions)
    final = state.final_obs
    assert final is not None
    torch.testing.assert_close(final.env_ids, ids)
    assert final.obs.policy.shape == state.obs.policy[ids].shape
    assert not torch.equal(final.obs.policy, state.obs.policy[ids])
    saved = final.obs.policy.clone()
    env.step(actions)
    torch.testing.assert_close(final.obs.policy, saved)
