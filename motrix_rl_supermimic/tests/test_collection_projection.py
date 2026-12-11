# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector inference projection preserves histories and real transitions."""

from collections.abc import Callable
from dataclasses import replace

import pytest
import torch
from _supermimic_toy import ToyEnvCfg, _ToyObservationCfg, register
from motrix_rl_supermimic.collector_history import CollectorHistory
from motrix_rl_supermimic.env import SuperMimicEnv
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.replay import transition_schema

from motrix_env_core.array.env import ArrayEnvState
from motrix_env_core.config import configclass
from motrix_env_core.manager.observations import (
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ObservationTermCfg,
    UniformNoiseCfg,
)
from motrix_env_core.registry import EnvBuildSpec


@pytest.fixture()
def eager_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    compile = torch.compile

    def eager(function, **kwargs):
        kwargs.pop("options", None)
        return compile(function, backend="eager", **kwargs)

    monkeypatch.setattr(torch, "compile", eager)


def test_collection_projection_preserves_inference_rng_and_transition_contract(eager_compile: None) -> None:
    register()
    cfg = ToyEnvCfg()
    cfg.max_episode_seconds = 2 * cfg.ctrl_dt
    cfg.observations["policy"] = replace(
        cfg.observations["policy"],
        history_length=10,
        flatten_history_dim=False,
        terms={"task": _ToyObservationCfg(add_noise=True)},
    )
    source_groups = cfg.observations.copy()
    projected = cfg.for_collection()
    # Both environments use the default capture request for strict RNG parity.
    assert projected is not cfg
    assert cfg.observations == source_groups
    assert set(projected.observations) == {"policy", "goal"}
    assert projected.observations["policy"] is not cfg.observations["policy"]
    full = EnvBuildSpec(SuperMimicEnv, cfg).make(num_envs=2, seed=7)
    collector = EnvBuildSpec(SuperMimicEnv, projected).make(num_envs=2, seed=7)
    rng = torch.get_rng_state()
    full.initialize()
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(rng)
    collector.initialize()
    assert torch.equal(torch.get_rng_state(), expected_rng)
    task = ImaginedTask(cfg.for_imagined(), "cpu")
    assert set(task.heads.observation_spec.groups) == {"policy", "value", "goal"}
    assert set(collector.observation_spec.groups) == {"policy", "goal"}
    assert collector.observation_spec.policy.history_length == 1
    assert collector.observation_spec.policy.frame_space == full.observation_spec.policy.frame_space
    assert collector.observation_spec["goal"].space == full.observation_spec["goal"].space
    assert collector.action_space == full.action_space
    assert transition_schema(
        state_dim=collector.world_state.size,
        context_dim=collector.world_context.size,
        action_dim=collector.action_space.shape[0],
    ) == transition_schema(
        state_dim=task.world_state.size,
        context_dim=task.world_context.size,
        action_dim=task.heads.action_dim,
    )

    history = CollectorHistory(2, full.observation_spec.policy, torch.device("cpu"))

    def compare(operation: Callable[[SuperMimicEnv], ArrayEnvState]) -> None:
        rng = torch.get_rng_state()
        full_result = operation(full)
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        projected_result = operation(collector)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert set(projected_result.obs.groups) == {"policy", "goal"}
        frame = projected_result.obs.policy.reshape(2, -1)
        if operation is initialize:
            history.initialize(frame)
        else:
            history.append(frame, projected_result.done)
        torch.testing.assert_close(history.window, full_result.obs.policy)
        torch.testing.assert_close(projected_result.obs["goal"], full_result.obs["goal"])
        if bool(full_result.truncated.any()):
            assert full_result.final_obs is not None
            assert projected_result.final_obs is not None
            assert set(projected_result.final_obs.obs.groups) == {"policy", "goal"}
            torch.testing.assert_close(projected_result.final_obs.env_ids, full_result.final_obs.env_ids)
            torch.testing.assert_close(
                projected_result.final_obs.obs.policy[:, 0], full_result.final_obs.obs.policy[:, -1]
            )
            torch.testing.assert_close(projected_result.final_obs.obs["goal"], full_result.final_obs.obs["goal"])

    def initialize(env: SuperMimicEnv) -> ArrayEnvState:
        env.initialize()
        return env.state

    compare(initialize)
    for _ in range(3):
        compare(lambda env: env.step(torch.full((2, 1), 0.1)))
        expected = full.snapshot_transition(full.state)
        actual = collector.snapshot_transition(collector.state)
        assert actual.keys() == expected.keys()
        for name in actual:
            torch.testing.assert_close(actual[name], expected[name])

    def reset(env: SuperMimicEnv) -> ArrayEnvState:
        env.reset(torch.tensor([1]))
        return env.state

    reset(full)
    reset(collector)
    assert cfg.observations == source_groups
    assert cfg.observations["policy"].history_length == 10
    # The learner retains the real critic mathematics, rather than a dummy value.
    transition = full.snapshot_transition(full.state)
    ctx = task.contexts.context(
        transition["f"],
        state=transition["s1"],
        action=transition["a"],
        previous=transition["a_prev"],
        xi=transition["xi"],
    )
    critic = task.heads.critic_observation(ctx)
    torch.testing.assert_close(critic[:, :1], transition["s1"][:, :1])
    assert critic.shape[-1] == task.heads.critic_observation_dim


def test_collection_skips_final_preview_but_records_owned_pre_reset_endpoint(
    eager_compile: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    register()
    cfg = ToyEnvCfg()
    cfg.max_episode_seconds = cfg.ctrl_dt
    # This endpoint/reset contract is independent of stochastic observations;
    # preview opt-out need not reproduce the full environment's RNG trajectory.
    cfg.observations["policy"] = replace(
        cfg.observations["policy"], terms={"task": _ToyObservationCfg(add_noise=False)}
    )
    projected = cfg.for_collection()
    full = EnvBuildSpec(SuperMimicEnv, cfg).make(num_envs=2, seed=7)
    collector = EnvBuildSpec(SuperMimicEnv, projected).make(num_envs=2, seed=7)

    def forbidden_preview(env_ids: torch.Tensor) -> None:
        pytest.fail("Collection must not invoke the final-observation hook")

    monkeypatch.setattr(collector, "_capture_final_obs", forbidden_preview)
    action = torch.full((2, 1), 0.1)
    full_result = full.step(action)
    result = collector.step(action, capture_final_obs=False)
    assert full_result.final_obs is not None
    assert result.final_obs is None
    assert bool(result.truncated.all())
    assert not bool(result.episode_steps.any())
    assert set(result.obs.groups) == {"policy", "goal"}
    expected = full.snapshot_transition(full_result)
    actual = collector.snapshot_transition(result)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
    # The reset policy sees zero velocity, but s1 must retain post-physics data.
    torch.testing.assert_close(result.obs.policy[:, 2], torch.zeros(2))
    torch.testing.assert_close(actual["s1"][:, 1], action[:, 0])
    assert bool((actual["s1"][:, 0] != actual["s"][:, 0]).all())
    saved_endpoint = actual["s1"].clone()
    collector.step(action * 2, capture_final_obs=False)
    torch.testing.assert_close(actual["s1"], saved_endpoint)


@pytest.mark.parametrize("topology", ["typed", "dict_terms", "typed_terms"])
@pytest.mark.parametrize("history_length,flatten", [(0, False), (1, True), (4, False), (4, True)])
def test_collection_normalizes_supported_declarations_without_mutating_source(
    eager_compile: None, topology: str, history_length: int, flatten: bool
) -> None:
    register()
    cfg = ToyEnvCfg()
    groups = cfg.observation_group_cfgs()
    source_policy = replace(
        groups["policy"],
        history_length=None,
        terms={"task": _ToyObservationCfg(history_length=history_length, flatten_history_dim=flatten)},
    )
    if topology == "typed":

        @configclass
        class Goal(ManagerObservationGroupCfg):
            terms: dict[str, ObservationTermCfg] = {
                "reference": groups["goal"]["reference"],
            }

        @configclass
        class Value(ManagerObservationGroupCfg):
            terms: dict[str, ObservationTermCfg] = {
                "task": groups["value"]["task"],
            }

        @configclass
        class Observations(ManagerObservationsCfg):
            policy: ManagerObservationGroupCfg = source_policy
            goal: ManagerObservationGroupCfg = Goal()
            value: ManagerObservationGroupCfg = Value()

        cfg.observations = Observations()
    else:
        cfg.observations = dict(groups)
        cfg.observations["policy"] = source_policy.to_dict() if topology == "dict_terms" else source_policy
    original_terms = cfg.observation_cfgs()["policy"]
    original_term = original_terms["task"]
    projected = cfg.for_collection()
    assert original_term.history_length == history_length
    assert original_term.flatten_history_dim == flatten
    assert cfg.observation_cfgs()["policy"]["task"] is original_term
    assert projected.observation_cfgs()["policy"]["task"] is not original_term
    full = EnvBuildSpec(SuperMimicEnv, cfg).make(num_envs=2, seed=7)
    collector = EnvBuildSpec(SuperMimicEnv, projected).make(num_envs=2, seed=7)
    full.initialize()
    collector.initialize()
    model = full.observation_spec.policy
    actual = collector.observation_spec.policy
    assert actual.history_length == 1
    assert actual.frame_space.shape == model.frame_space.shape
    assert actual.flatten_history_dim == model.flatten_history_dim
    assert actual.frame_space.dtype == model.frame_space.dtype
    assert full.observation_spec.policy.history_length == max(1, history_length)
    assert set(collector.observation_spec.groups) == {"policy", "goal"}
    assert cfg.observation_cfgs()["policy"]["task"].history_length == history_length


@pytest.mark.parametrize("enabled", [False, True])
def test_collection_term_history_preserves_group_noise_and_rng(eager_compile: None, enabled: bool) -> None:
    register()
    cfg = ToyEnvCfg()
    source = replace(
        cfg.observations["policy"],
        history_length=None,
        enable_corruption=enabled,
        terms={"task": _ToyObservationCfg(add_noise=False, noise=UniformNoiseCfg(amplitude=0.25))},
    )
    cfg.observations["policy"] = source
    projected = cfg.for_collection()
    full = EnvBuildSpec(SuperMimicEnv, cfg).make(num_envs=2, seed=7)
    collector = EnvBuildSpec(SuperMimicEnv, projected).make(num_envs=2, seed=7)
    rng = torch.get_rng_state()
    full.initialize()
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(rng)
    collector.initialize()
    torch.testing.assert_close(collector.state.obs.policy, full.state.obs.policy)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    for _ in range(2):
        rng = torch.get_rng_state()
        expected = full.step(torch.full((2, 1), 0.1)).obs.policy.clone()
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        actual = collector.step(torch.full((2, 1), 0.1)).obs.policy
        torch.testing.assert_close(actual, expected)
        assert torch.equal(torch.get_rng_state(), expected_rng)
    assert source.history_length is None
    assert source.terms["task"].history_length == 0
    assert source.enable_corruption is enabled


@pytest.mark.parametrize("flatten", [False, True])
def test_collection_group_level_history_zero_preserves_flat_frame_contract(eager_compile: None, flatten: bool) -> None:
    register()
    cfg = ToyEnvCfg()
    source = replace(cfg.observations["policy"], history_length=0, flatten_history_dim=flatten)
    cfg.observations["policy"] = source
    projected = cfg.for_collection()
    full = EnvBuildSpec(SuperMimicEnv, cfg).make(num_envs=2, seed=7)
    collector = EnvBuildSpec(SuperMimicEnv, projected).make(num_envs=2, seed=7)
    full.initialize()
    collector.initialize()
    assert source.history_length == 0
    assert source.flatten_history_dim == flatten
    assert projected.observations["policy"] is not source
    assert collector.observation_spec.policy.history_length == 1
    assert collector.observation_spec.policy.flatten_history_dim is True
    assert full.observation_spec.policy.flatten_history_dim is True
    assert collector.observation_spec.policy.space.shape == full.observation_spec.policy.space.shape
    assert collector.observation_spec.policy.frame_space.dtype == full.observation_spec.policy.frame_space.dtype
    assert collector.state.obs.policy.shape == full.state.obs.policy.shape
