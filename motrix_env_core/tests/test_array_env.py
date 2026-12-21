# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the ArrayEnv hierarchy and final-observation lifecycle."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from motrix_env_core.array.env import ArrayEnv, ArrayEnvState, EnvObs, FinalObs
from motrix_env_core.base import EnvCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.direct.env import DirectEnv
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.sim.backend import RenderConfig, SimRenderer


class _CounterEnv(ArrayEnv):
    """Exercise the frontend lifecycle without constructing a simulator backend."""

    def __init__(self, *, with_value: bool = False):
        super().__init__(EnvCfg(scene=SceneCfg(), ctrl_dt=1.0, max_episode_seconds=3.0), num_envs=4)
        policy_space = gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32)
        value_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32) if with_value else None
        groups = {"policy": ObservationGroupSpec(policy_space)}
        if value_space is not None:
            groups["value"] = ObservationGroupSpec(value_space)
        self._reward = torch.zeros(self.num_envs)
        self._terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        self._reward_terms: dict = {}
        self._observation_spec = ObservationSpec(groups)
        self._action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.counters = np.zeros(self.num_envs, dtype=np.float32)
        self.next_terminated = np.zeros(self.num_envs, dtype=bool)
        self.next_errors = torch.zeros(self.num_envs, dtype=torch.int32)
        self.reset_rows: list[torch.Tensor] = []
        self.physics_steps = 0
        self.observation_calls = 0

    @property
    def state(self) -> ArrayEnvState:
        return ArrayEnvState(
            obs=self._obs,
            reward=self._reward,
            terminated=self._terminated,
            truncated=self._truncated,
            episode_steps=self._episode_steps,
            reward_terms=self._reward_terms,
            metrics=self._metrics,
            final_obs=self._final_obs,
        )

    def _clear_failed_rewards(self) -> None:
        self._reward.masked_fill_(self.engine_error_mask, 0.0)

    def _init_owned_state(self) -> None:
        self._obs = self._zeros_obs(self.observation_spec)
        self._reward.zero_()
        self._terminated.zero_()

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_space

    def _execute_reset(self, env_ids: torch.Tensor) -> None:
        self.reset_rows.append(env_ids.clone())
        self.counters[env_ids.numpy()] = 0.0
        self._episode_steps.index_fill_(0, env_ids, 0)

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        return None

    def physics_step(self) -> None:
        self.physics_steps += 1
        self.counters += 1.0
        self.engine_error_codes.copy_(self.next_errors)

    def compute_transition(self, state: ArrayEnvState) -> None:
        state.reward[:] = torch.from_numpy(self.counters)
        state.terminated[:] = torch.from_numpy(self.next_terminated)
        return None

    def compute_observation(self, state: ArrayEnvState) -> None:
        self.observation_calls += 1
        counters = torch.from_numpy(self.counters)
        state.obs.policy[:, 0] = counters
        if state.obs.value is not None:
            state.obs.value[:, 0] = counters
            state.obs.value[:, 1] = -counters
        return None

    def create_renderer(self, config: RenderConfig) -> SimRenderer:
        raise NotImplementedError("The counter environment has no simulator or renderer")


def test_selected_reset_requires_a_full_batch_and_does_not_advance_time() -> None:
    env = _CounterEnv(with_value=True)
    ids = torch.tensor([3, 1])
    with pytest.raises(RuntimeError, match="without row IDs"):
        env.reset(ids)
    env.reset()
    env.step(torch.zeros(4, 1))
    state = env.reset(ids)
    assert state.obs.policy[:, 0].tolist() == [1, 0, 1, 0]
    assert state.obs["value"][:, 1].tolist() == [-1, 0, -1, 0]
    assert state.episode_steps.tolist() == [1, 0, 1, 0]
    assert env.common_steps.item() == 1


def test_control_clock_survives_resets_and_reset_reads_completed_lengths() -> None:
    lengths = []

    class ClockEnv(_CounterEnv):
        def _execute_reset(self, env_ids: torch.Tensor) -> None:
            lengths.append(self.state.episode_steps[env_ids])
            super()._execute_reset(env_ids)

    env = ClockEnv()
    clock = env.common_steps
    torch.testing.assert_close(clock, torch.zeros((), dtype=torch.long, device=env.device))
    _step(env)
    env.next_terminated[1] = True
    state = _step(env)
    assert lengths[-1].tolist() == [2]
    assert state.episode_steps.tolist() == [2, 0, 2, 2]
    state = env.reset()
    assert lengths[-1].tolist() == [2, 0, 2, 2]
    assert not state.episode_steps.any()
    assert clock == 2
    _step(env)
    assert clock == 3


def test_array_env_does_not_impose_a_step_limit() -> None:
    env = _CounterEnv()
    env.reset()
    env.state.episode_steps.fill_(2)
    state = _step(env)
    assert not env.has_truncation
    assert not state.truncated.any()
    assert state.episode_steps.tolist() == [3] * 4


class _TruncatingCounterEnv(_CounterEnv):
    @property
    def has_truncation(self) -> bool:
        return True

    def _update_truncate(self) -> None:
        self._truncated.copy_(self._episode_steps >= 3)


class _FinalCounterEnv(_TruncatingCounterEnv):
    def __init__(self, *, with_value: bool = False):
        super().__init__(with_value=with_value)
        self.capture_rows: list[torch.Tensor] = []
        self.capture_episode_steps: list[torch.Tensor] = []
        self.capture_rewards: list[torch.Tensor] = []

    def _capture_final_obs(self, env_ids: torch.Tensor) -> FinalObs:
        self.capture_rows.append(env_ids.clone())
        self.capture_episode_steps.append(self.state.episode_steps[env_ids].clone())
        self.capture_rewards.append(self.state.reward[env_ids].clone())
        policy = torch.from_numpy(self.counters[env_ids.numpy(), None].copy())
        value = torch.cat((policy, -policy), dim=1) if self.observation_spec.value is not None else None
        groups = {"policy": policy}
        if value is not None:
            groups["value"] = value
        return FinalObs(env_ids=env_ids.clone(), obs=EnvObs(groups))


def _step(env: _CounterEnv) -> ArrayEnvState:
    return env.step(torch.zeros((env.num_envs, 1), dtype=torch.float32))


def test_session_device_covers_rollout_and_reset_callbacks() -> None:
    class Task(_CounterEnv):
        def _execute_reset(self, env_ids: torch.Tensor) -> None:
            assert torch.zeros(env_ids.numel()).device == self.device
            super()._execute_reset(env_ids)

        def compute_observation(self, state: ArrayEnvState) -> None:
            assert torch.zeros(1).device == self.device
            super().compute_observation(state)

        def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
            assert torch.zeros(1).device == self.device

    env = Task()
    actions = torch.zeros((env.num_envs, 1))
    with torch.device("meta"):
        with env.device_context():
            env.reset()
            env.reset(torch.tensor([1]))
            env.next_terminated[2] = True
            env.step(actions)
        assert torch.zeros(1).device.type == "meta"
    assert [ids.tolist() for ids in env.reset_rows] == [[0, 1, 2, 3], [1], [2]]


def test_failed_reset_restores_callers_device() -> None:
    class Task(_CounterEnv):
        def _execute_reset(self, env_ids: torch.Tensor) -> None:
            assert torch.zeros(1).device == self.device
            raise ValueError("reset failed")

    env = Task()
    with torch.device("meta"):
        with pytest.raises(ValueError, match="reset failed"), env.device_context():
            env.reset()
        assert torch.zeros(1).device.type == "meta"


def test_observation_preparation_is_step_only_and_receives_post_reset_state() -> None:
    class PreparingEnv(_CounterEnv):
        def __init__(self):
            super().__init__()
            self.prepare_calls = 0

        def _pre_compute_observation(self) -> None:
            self.prepare_calls += 1
            # This lane has already auto-reset when the hook selects a target.
            assert self.counters[1] == 0
            self._obs = self._zeros_obs(self.observation_spec)

    env = PreparingEnv()
    initial = env.reset()
    env.compute_observation(env.state)
    assert env.prepare_calls == 0
    starting_obs = initial.obs.policy.clone()
    env.next_terminated[1] = True

    result = _step(env)
    assert env.prepare_calls == 1
    assert result.obs is not initial.obs
    torch.testing.assert_close(initial.obs.policy, starting_obs)
    torch.testing.assert_close(result.obs.policy[:, 0], torch.tensor([1.0, 0.0, 1.0, 1.0]))


def test_initial_state_finalization_receives_reset_data_before_observation_publication() -> None:
    class FinalizingEnv(_CounterEnv):
        def __init__(self) -> None:
            super().__init__()
            self.finalized_values: list[np.ndarray] = []

        def _execute_reset(self, env_ids: torch.Tensor) -> None:
            super()._execute_reset(env_ids)
            self.counters[env_ids.numpy()] = len(self.reset_rows)

        def _finalize_initial_state(self) -> None:
            self.finalized_values.append(self.counters.copy())
            assert self.observation_calls == len(self.finalized_values) - 1

    env = FinalizingEnv()
    assert env.reset_rows == []
    for reset_count in (1, 2):
        state = env.reset()
        assert len(env.reset_rows) == reset_count
        assert len(env.finalized_values) == reset_count
        np.testing.assert_array_equal(env.finalized_values[-1], np.full(4, reset_count))
        torch.testing.assert_close(state.obs.policy, torch.full((4, 1), float(reset_count)))


def test_physics_errors_merge_with_task_termination_and_auto_reset() -> None:
    env = _CounterEnv()
    env.reset()
    status = env.engine_error_codes
    env.next_errors[1] = 7
    env.next_terminated[2] = True

    state = _step(env)

    assert state.terminated.tolist() == [False, True, True, False]
    assert not bool(state.truncated.any())
    assert state.episode_steps.tolist() == [1, 0, 0, 1]
    assert env.reset_rows[-1].tolist() == [1, 2]
    assert len(env.reset_rows) == 2  # initialization plus one done reset
    assert state.obs.policy[:, 0].tolist() == [1, 0, 0, 1]
    assert env.engine_error_mask.tolist() == [False, True, False, False]
    assert state.reward[1] == 0
    assert status.tolist() == [0, 7, 0, 0]

    env.next_errors.zero_()
    env.next_terminated[:] = False
    state = _step(env)

    assert not bool(state.done.any())
    assert not bool(env.engine_error_mask.any())
    assert not bool(status.any())
    assert state.episode_steps.tolist() == [2, 1, 1, 2]


@pytest.mark.parametrize("failed_reward", [float("nan"), float("inf"), -float("inf")])
def test_physics_error_clears_nonfinite_reward_without_changing_healthy_rows(failed_reward: float) -> None:
    env = _CounterEnv()
    env.reset()
    env.next_errors[1] = 2
    env.next_terminated[2] = True
    env.counters[1] = failed_reward

    state = _step(env)

    torch.testing.assert_close(state.reward, torch.tensor([1.0, 0.0, 1.0, 1.0]))
    assert state.terminated.tolist() == [False, True, True, False]
    assert bool(torch.isfinite(state.obs.policy).all())


def test_physics_error_preserves_time_limit_truncation() -> None:
    env = _FinalCounterEnv()
    env.reset()
    env.state.episode_steps[1] = 2
    env.next_errors[1] = 7

    state = _step(env)

    assert bool(state.terminated[1])
    assert bool(state.truncated[1])
    assert state.final_obs is not None
    assert state.final_obs.env_ids.tolist() == [1]
    assert state.reward[1] == 0


@pytest.mark.parametrize("with_value", [False, True])
def test_observation_spec_controls_state_allocation_and_optional_value(with_value: bool) -> None:
    env = _CounterEnv(with_value=with_value)
    env.reset()
    spec = env.observation_spec
    state = env.state
    assert spec.policy.history_length == 1
    assert state.obs.policy.shape[1:] == spec.policy.space.shape
    assert spec.policy.frame_space is spec.policy.space
    if with_value:
        assert spec.value is not None
        assert spec.value.history_length == 1
        assert state.obs.value.shape[1:] == spec.value.space.shape
        assert spec.value.frame_space is spec.value.space
        assert spec.value_or_policy is spec.value
    else:
        assert spec.value is None
        assert state.obs.value is None
        assert spec.value_or_policy is spec.policy


def test_direct_env_inherits_array_env() -> None:
    assert issubclass(DirectEnv, ArrayEnv)


def test_manager_env_is_array_env_sibling_of_direct_env() -> None:
    assert issubclass(ManagerEnv, ArrayEnv)
    assert not issubclass(ManagerEnv, DirectEnv)


@pytest.mark.parametrize("with_value", [False, True])
def test_final_obs_absent_on_init_and_nontruncated_step(with_value: bool) -> None:
    env = _FinalCounterEnv(with_value=with_value)
    env.reset()
    initial = env.state

    assert initial.final_obs is None
    np.testing.assert_array_equal(initial.obs.policy, np.zeros((4, 1)))
    np.testing.assert_array_equal(env.reset_rows[0], np.arange(4))
    assert env.physics_steps == 0
    assert env.observation_calls == 1
    assert env.capture_rows == []

    state = _step(env)

    assert state.final_obs is None
    assert not state.truncated.any()
    assert not state.terminated.any()
    np.testing.assert_array_equal(state.episode_steps, np.ones(4))
    np.testing.assert_array_equal(state.obs.policy, np.ones((4, 1)))
    assert env.physics_steps == 1
    assert env.observation_calls == 2
    assert len(env.reset_rows) == 1
    assert env.capture_rows == []


@pytest.mark.parametrize("with_value", [False, True])
def test_final_obs_contains_only_truncated_rows_before_auto_reset(with_value: bool) -> None:
    env = _FinalCounterEnv(with_value=with_value)
    env.reset()
    env.state.episode_steps[:] = torch.tensor([2, 0, 2, 0])
    env.counters[:] = [10, 20, 30, 40]
    env.next_terminated[1] = True

    state = _step(env)

    final = state.final_obs
    assert isinstance(final, FinalObs)
    assert isinstance(final.obs, EnvObs)
    np.testing.assert_array_equal(state.truncated, [True, False, True, False])
    np.testing.assert_array_equal(state.terminated, [False, True, False, False])
    np.testing.assert_array_equal(final.env_ids, [0, 2])
    np.testing.assert_array_equal(final.obs.policy, [[11], [31]])
    np.testing.assert_array_equal(env.capture_rows[0], [0, 2])
    np.testing.assert_array_equal(env.capture_episode_steps[0], [3, 3])
    np.testing.assert_array_equal(env.capture_rewards[0], [11, 31])
    np.testing.assert_array_equal(env.reset_rows[-1], [0, 1, 2])
    np.testing.assert_array_equal(state.episode_steps, [0, 0, 0, 1])
    np.testing.assert_array_equal(state.obs.policy, [[0], [0], [0], [41]])
    assert env.observation_calls == 2
    assert not np.shares_memory(final.obs.policy, env.counters)
    assert not np.shares_memory(final.obs.policy, state.obs.policy)
    if with_value:
        np.testing.assert_array_equal(final.obs.value, [[11, -11], [31, -31]])
        np.testing.assert_array_equal(state.obs.value, [[0, 0], [0, 0], [0, 0], [41, -41]])
        assert final.obs.value_or_policy is final.obs.value
        assert not np.shares_memory(final.obs.value, state.obs.value)
    else:
        assert final.obs.value is None
        assert state.obs.value is None
        assert final.obs.value_or_policy is final.obs.policy


@pytest.mark.parametrize("with_value", [False, True])
def test_retained_final_obs_survives_later_steps_and_full_reset(with_value: bool) -> None:
    env = _FinalCounterEnv(with_value=with_value)
    env.reset()
    env.state.episode_steps[:] = torch.tensor([2, 0, 2, 0])
    env.counters[:] = [10, 20, 30, 40]
    retained = _step(env)
    final = retained.final_obs
    assert final is not None

    current = _step(env)
    assert current is not retained
    assert current.final_obs is None
    assert retained.final_obs is final
    assert len(env.capture_rows) == 1

    # A subsequent capture must not overwrite the first transition's snapshot.
    env.state.episode_steps[1] = 2
    later = _step(env)
    assert later.final_obs is not None
    assert later.final_obs is not final
    np.testing.assert_array_equal(later.final_obs.env_ids, [1, 3])
    np.testing.assert_array_equal(later.final_obs.obs.policy, [[23], [43]])

    env.reset()

    reinitialized = env.state
    assert reinitialized.final_obs is None
    assert retained.final_obs is final
    np.testing.assert_array_equal(final.env_ids, [0, 2])
    np.testing.assert_array_equal(final.obs.policy, [[11], [31]])
    if with_value:
        np.testing.assert_array_equal(final.obs.value, [[11, -11], [31, -31]])
    else:
        assert final.obs.value is None


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize("with_value", [False, True])
def test_capture_request_preserves_truncation_and_reset(capture: bool, with_value: bool) -> None:
    env = _FinalCounterEnv(with_value=with_value)
    env.reset()
    env.state.episode_steps[:] = torch.tensor([2, 0, 2, 0])
    env.next_terminated[1] = True
    state = env.step(torch.zeros((env.num_envs, 1)), capture_final_obs=capture)
    assert state.truncated.tolist() == [True, False, True, False]
    assert state.terminated.tolist() == [False, True, False, False]
    assert state.episode_steps.tolist() == [0, 0, 0, 1]
    assert env.reset_rows[-1].tolist() == [0, 1, 2]
    torch.testing.assert_close(state.obs.policy, torch.tensor([[0.0], [0.0], [0.0], [1.0]]))
    assert state.obs.policy.shape == (4, 1)
    if with_value:
        assert state.obs.value.shape == (4, 2)
    assert (state.final_obs is not None) is capture
    assert len(env.capture_rows) == int(capture)
    env.next_terminated[:] = False
    assert _step(env).final_obs is None
    assert len(env.capture_rows) == int(capture)


def test_capture_request_can_toggle_without_stale_final_obs_or_mutating_owned_snapshot() -> None:
    env = _FinalCounterEnv(with_value=True)
    env.reset()
    action = torch.zeros((env.num_envs, 1))
    env.state.episode_steps[0] = 2
    env.counters[0] = 10
    retained = env.step(action, capture_final_obs=True)
    final = retained.final_obs
    assert final is not None
    saved_policy = final.obs.policy.clone()
    saved_value = final.obs.value.clone()

    env.state.episode_steps[0] = 2
    skipped = env.step(action, capture_final_obs=False)
    assert skipped.final_obs is None
    assert len(env.capture_rows) == 1
    assert skipped.truncated.tolist() == [True, False, False, False]
    assert skipped.episode_steps.tolist() == [0, 2, 2, 2]
    assert env.reset_rows[-1].tolist() == [0]
    torch.testing.assert_close(skipped.obs.policy[:, 0], torch.tensor([0.0, 2.0, 2.0, 2.0]))

    env.state.episode_steps[0] = 2
    resumed = env.step(action, capture_final_obs=True)
    assert resumed.final_obs is not None
    assert resumed.final_obs is not final
    assert len(env.capture_rows) == 2
    assert bool(resumed.truncated.all())
    assert not bool(resumed.episode_steps.any())
    torch.testing.assert_close(resumed.obs.policy, torch.zeros(4, 1))
    torch.testing.assert_close(resumed.final_obs.obs.policy, torch.tensor([[1.0], [3.0], [3.0], [3.0]]))
    assert retained.final_obs is final
    torch.testing.assert_close(final.env_ids, torch.tensor([0]))
    torch.testing.assert_close(final.obs.policy, saved_policy)
    torch.testing.assert_close(final.obs.value, saved_value)
    assert skipped.final_obs is None


def test_default_final_obs_hook_is_unsupported_on_truncation() -> None:
    env = _TruncatingCounterEnv()
    env.reset()
    env.state.episode_steps[2] = 2
    env.counters[2] = 10.0

    state = _step(env)

    assert state.final_obs is None
    np.testing.assert_array_equal(state.truncated, [False, False, True, False])
    np.testing.assert_array_equal(env.reset_rows[-1], [2])
    np.testing.assert_array_equal(state.obs.policy, [[1], [1], [0], [1]])
    np.testing.assert_array_equal(state.episode_steps, [1, 1, 0, 1])


def test_metric_snapshots_preserve_scalar_counter_and_sum_precision() -> None:
    env = _CounterEnv()
    state = env.reset()
    total = torch.tensor(100_000_000.0, dtype=torch.float64)
    count = torch.tensor(2**24, dtype=torch.int64)
    state.metrics.update({"sum": total, "count": count, "trigger_rate": torch.tensor([True, False])})
    before = state.process_metrics()
    total.add_(1)
    count.add_(1)
    after = state.process_metrics()
    assert after["sum"] - before["sum"] == 1.0
    assert after["count"] - before["count"] == 1.0
    assert after["trigger_rate"] == 0.5
