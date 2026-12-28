# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the basic DirectEnv step pipeline.

Every basic Direct environment must follow the split:

- ``reset(env_ids)`` publishes the selected rows and returns the full state;
- ``compute_transition`` executes the read program exactly once at the top and
  advances task state and fills transition outputs, never obs;
- ``compute_observation`` fully rebuilds obs from the cache left by the last
  read-program execution — it must not execute reads itself and must not
  modify reward, termination, or reward_terms.
"""

from collections.abc import Iterable

import numpy as np
import pytest
import torch

from motrix_env_core import registry
from motrix_env_core.array.env import ArrayEnvState, EnvObs

# One registered name per basic DirectEnv family.
_BASIC_ENVS = [
    "cartpole",
    "pendulum",
    "point_mass",
    "acrobot",
    "bounce_ball",
    "dm-cheetah",
    "dm-hopper-stand",
    "dm-humanoid-stand",
    "dm-finger-spin",
    "dm-finger-turn-easy",
    "dm-lqr-2-1",
    "dm-reacher",
    "dm-manipulator-bring-ball",
    "stewart",
    "dm-walker",
    "dm-quadruped-walk",
    "dm-quadruped-fetch",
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


@pytest.mark.parametrize("env_name", _BASIC_ENVS)
def test_basic_env_step_and_auto_reset(env_name: str) -> None:
    num_envs = 2
    env = registry.make(env_name, num_envs=num_envs)
    rng = np.random.default_rng(0)
    state = None
    # Enough steps that mid-episode auto-resets (partial rows) are exercised.
    for _ in range(5):
        state = env.step(_random_actions(env, rng))
        _assert_finite_state(state, num_envs, env.observation_spec.policy.space.shape)

    assert state is not None
    if env_name == "dm-manipulator-bring-ball":
        assert env.sim_data["grasp_pos"].shape == (num_envs, 1, 3)
        assert env.sim_data["grasp_quat"].shape == (num_envs, 1, 4)
    elif env_name == "dm-quadruped-fetch":
        assert env.sim_data["ball_geom_pos"].shape == (num_envs, 1, 3)
    # All rows may legitimately terminate together; the contract is the finite
    # post-step state and the observation refresh, not a particular termination pattern.


@pytest.mark.parametrize("env_name", _BASIC_ENVS)
def test_compute_transition_executes_once_and_never_touches_obs(env_name: str) -> None:
    num_envs = 2
    env = registry.make(env_name, num_envs=num_envs)
    rng = np.random.default_rng(1)
    for _ in range(2):
        env.step(_random_actions(env, rng))

    state = env.state
    obs_before = state.obs.policy.clone()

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


@pytest.mark.parametrize("env_name", _BASIC_ENVS)
def test_compute_observation_reads_cache_without_executing(env_name: str) -> None:
    num_envs = 2
    env = registry.make(env_name, num_envs=num_envs)
    rng = np.random.default_rng(2)
    for _ in range(2):
        env.step(_random_actions(env, rng))

    state = env.state
    reward_before = state.reward.clone()
    terminated_before = state.terminated.clone()
    truncated_before = state.truncated.clone()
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
    # Reward / termination / reward_terms must not be modified by observation.
    torch.testing.assert_close(observed.reward, reward_before, rtol=0, atol=0)
    torch.testing.assert_close(observed.terminated, terminated_before, rtol=0, atol=0)
    torch.testing.assert_close(observed.truncated, truncated_before, rtol=0, atol=0)
    assert observed.reward_terms is state.reward_terms
    for key, value in reward_terms_before.items():
        assert key in observed.reward_terms
        torch.testing.assert_close(observed.reward_terms[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("env_name", ["dm-finger-spin", "dm-finger-turn-easy", "dm-manipulator-bring-ball"])
def test_joint_observations_preserve_declared_named_order(env_name: str) -> None:
    """Named reset channels and observations agree despite different tree orders."""
    from motrix_env_core.sim.selection.joint import JointSelector
    from motrix_env_core.sim.write import JointPositionWrite, JointVelocityWrite

    env = registry.make(env_name, num_envs=2, headless=True)
    env.reset()
    if env_name == "dm-manipulator-bring-ball":
        names = ("arm_root", "arm_shoulder", "arm_elbow", "arm_wrist", "finger", "fingertip", "thumb", "thumbtip")
    else:
        names = ("proximal", "distal", "hinge")
    positions = torch.linspace(-0.2, 0.2, len(names)).expand(2, -1)
    velocities = torch.linspace(0.3, 0.9, len(names)).expand(2, -1)
    writes = env.sim.compile_writes(
        {
            "pos": JointPositionWrite(selection=JointSelector(entity=None, names=names)),
            "vel": JointVelocityWrite(selection=JointSelector(entity=None, names=names)),
        }
    )
    writes.buffer("pos").copy_(positions)
    writes.buffer("vel").copy_(velocities)
    writes.execute()
    env.sim_data.execute()
    env.compute_observation(env.state)
    obs = env.state.obs.policy
    if env_name == "dm-manipulator-bring-ball":
        expected_pos = torch.stack((positions.sin(), positions.cos()), dim=-1).flatten(1)
        torch.testing.assert_close(obs[:, :16], expected_pos)
        torch.testing.assert_close(obs[:, 16:24], velocities)
    else:
        torch.testing.assert_close(obs[:, :2], positions[:, :2])
        torch.testing.assert_close(obs[:, 4:7], velocities)


@pytest.mark.parametrize("env_name", ["franka-open-cabinet", "rm65-open-cabinet"])
def test_cabinet_drawer_channels_follow_joint_names(env_name: str) -> None:
    from motrix_env_core.sim.selection.joint import JointSelector
    from motrix_env_core.sim.write import JointPositionWrite, JointVelocityWrite

    env = registry.make(env_name, num_envs=2, headless=True)
    env.reset()
    names = ("drawer_bottom_joint", "door_left_joint", "drawer_top_joint", "door_right_joint")
    positions = torch.tensor([[0.12, 0.24, 0.36, 0.48]]).expand(2, -1)
    velocities = torch.tensor([[0.15, 0.25, 0.35, 0.45]]).expand(2, -1)
    writes = env.sim.compile_writes(
        {
            "pos": JointPositionWrite(selection=JointSelector(entity=None, names=names)),
            "vel": JointVelocityWrite(selection=JointSelector(entity=None, names=names)),
        }
    )
    writes.buffer("pos").copy_(positions)
    writes.buffer("vel").copy_(velocities)
    writes.execute()
    env.sim_data.execute()
    if env_name == "franka-open-cabinet":
        env.compute_observation(env.state)
        torch.testing.assert_close(env.state.obs.policy[:, -2], positions[:, names.index("drawer_top_joint")])
        torch.testing.assert_close(env.state.obs.policy[:, -1], velocities[:, names.index("drawer_top_joint")])
    else:
        terms = env._compute_open_reward_terms(env._cfg.reward, torch.zeros(2))
        torch.testing.assert_close(terms["open_dist"], positions[:, names.index("drawer_bottom_joint")])


def test_acrobot_reset_restarts_only_selected_episode_counters() -> None:
    env = registry.make("acrobot", num_envs=2)
    actions = torch.zeros((2, *env.action_space.shape))
    for _ in range(3):
        env.step(actions)

    before = env._step_count.clone()
    assert bool((before > 0).all())
    env.reset(torch.tensor([0]))
    assert env._step_count[0] == 0
    assert env._step_count[1] == before[1]

    env.reset()
    assert bool((env._step_count == 0).all())
    assert bool((env.state.episode_steps == 0).all())
    assert not bool(env.step(actions).terminated.any())


@pytest.mark.parametrize("env_name", _BASIC_ENVS)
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
