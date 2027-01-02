# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""SKRL owns borrowed episode tensors until its actual tracking write window."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from motrix_rl_skrl.diagnostics import SkrlDiagnostics

from motrix_env_core.rl.metrics import EpisodeMetricBatch


def test_reward_batches_keep_historical_weighting_and_ongoing_totals_across_writes() -> None:
    diagnostics = SkrlDiagnostics()
    first = diagnostics.record_step(
        reward_terms={"score": torch.tensor([10.0, 1.0, 1.0])},
        gauges={},
        done=torch.tensor([True, False, False]),
    )
    assert first["Reward Instant / score (mean)"] == 4.0
    assert first["Reward Instant / score (min)"] == 1.0
    assert first["Reward Instant / score (max)"] == 10.0
    assert first["Reward Total/ score (mean)"] == 10.0
    diagnostics.collect_episodes()  # A write does not clear unfinished reward totals.
    second = diagnostics.record_step(
        reward_terms={"score": torch.tensor([2.0, 1.0, 3.0])},
        gauges={"error": 2.0},
        done=torch.tensor([True, True, True]),
    )
    assert second["Reward Total/ score (mean)"] == pytest.approx(8.0 / 3.0)
    assert second["Reward Total/ score (min)"] == 2.0
    assert second["Reward Total/ score (max)"] == 4.0
    assert second["metrics / error (mean)"] == 2.0
    assert second["metrics / error (min)"] == 2.0
    assert second["metrics / error (max)"] == 2.0
    # SKRL's writer takes a mean of the per-done-batch means, not episode weights.
    assert np.mean([first["Reward Total/ score (mean)"], second["Reward Total/ score (mean)"]]) == pytest.approx(
        19.0 / 3.0
    )
    third = diagnostics.record_step(
        reward_terms={"score": torch.ones(3)}, gauges={}, done=torch.ones(3, dtype=torch.bool)
    )
    assert third["Reward Total/ score (mean)"] == 1.0


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_real_skrl_writer_keeps_reward_batch_means_extrema_and_ongoing_totals(backend: str) -> None:
    if backend == "jax":
        pytest.importorskip("jax")
        pytest.importorskip("flax")
        from motrix_rl_skrl.jax.train.ppo import PPO

        array = np.asarray
    else:
        from motrix_rl_skrl.torch.train.ppo import PPO

        array = torch.as_tensor

    agent = PPO(models={}, device="cpu", cfg={"experiment": {"write_interval": 1}})
    agent.writer = Mock()
    zeros = array([[0.0], [0.0], [0.0]])

    def record(reward, terminated, truncated, timestep):
        agent.record_transition(
            observations=zeros,
            states=zeros,
            actions=zeros,
            rewards=zeros,
            next_observations=zeros,
            next_states=zeros,
            terminated=array(terminated).reshape(3, 1),
            truncated=array(truncated).reshape(3, 1),
            infos={"Reward": {"score": torch.tensor(reward)}},
            timestep=timestep,
            timesteps=10,
        )

    record([10.0, 1.0, 1.0], [True, False, False], [False, False, False], 0)
    record([2.0, 1.0, 3.0], [True, False, False], [False, True, True], 1)
    agent.write_tracking_data(timestep=2, timesteps=10)
    written = {call.kwargs["tag"]: call.kwargs["value"] for call in agent.writer.add_scalar.call_args_list}
    assert written["Reward Instant / score (mean)"] == pytest.approx(3.0)
    assert written["Reward Instant / score (min)"] == 1.0
    assert written["Reward Instant / score (max)"] == 10.0
    assert written["Reward Total/ score (mean)"] == pytest.approx(19.0 / 3.0)
    assert written["Reward Total/ score (min)"] == 2.0
    assert written["Reward Total/ score (max)"] == 10.0

    record([1.0, 2.0, 3.0], [False, False, False], [False, False, False], 2)
    agent.write_tracking_data(timestep=3, timesteps=10)
    agent.writer.reset_mock()
    record([1.0, 1.0, 1.0], [True, True, True], [False, False, False], 3)
    agent.write_tracking_data(timestep=4, timesteps=10)
    written = {call.kwargs["tag"]: call.kwargs["value"] for call in agent.writer.add_scalar.call_args_list}
    assert written["Reward Total/ score (mean)"] == 3.0
    assert written["Reward Total/ score (min)"] == 2.0
    assert written["Reward Total/ score (max)"] == 4.0


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_episode_metrics_weight_completed_episodes_until_tracking_write(backend: str) -> None:
    if backend == "jax":
        pytest.importorskip("jax")
        pytest.importorskip("flax")
        from motrix_rl_skrl.jax.train.ppo import PPO

        array = np.asarray
    else:
        from motrix_rl_skrl.torch.train.ppo import PPO

        array = torch.as_tensor

    # No model/memory is needed when recording evaluation transitions. Use the
    # real SKRL tracker/writer to exercise its averaging and clear behavior.
    agent = PPO(models={}, device="cpu", cfg={"experiment": {"write_interval": 1}})
    agent.writer = Mock()
    other_agent = PPO(models={}, device="cpu", cfg={"experiment": {"write_interval": 0}})
    zeros = array([[0.0], [0.0], [0.0]])
    done = array([[True], [True], [True]])
    ongoing = array([[False], [False], [False]])
    total = torch.zeros(3, dtype=torch.float64)
    count = torch.zeros(3, dtype=torch.int64)
    episodes = {"score/count": EpisodeMetricBatch(total=total, count=count)}

    def record(gauges: dict[str, float], timestep: int) -> None:
        agent.record_transition(
            observations=zeros,
            states=zeros,
            actions=zeros,
            rewards=zeros,
            next_observations=zeros,
            next_states=zeros,
            terminated=done,
            truncated=ongoing,
            infos={
                "metrics": gauges,
                "episode_metrics": episodes,
                "Reward": {"alive": torch.ones(3)},
            },
            timestep=timestep,
            timesteps=10,
        )

    total[0], count[0] = 10.0, 1
    record({"score/sum": 2.0}, 0)
    # The next env step reuses the borrowed tensors. Recording must already
    # have copied them, without projecting episode ratios into tracking_data.
    total.zero_()
    count.zero_()
    record({}, 1)
    total.fill_(2.0)
    count.fill_(1)
    record({"score/sum": 4.0}, 2)
    total.zero_()
    count.zero_()
    assert not agent.writer.add_scalar.called
    assert "metrics / episode/score/count (mean)" not in agent.tracking_data
    agent.write_tracking_data(timestep=3, timesteps=10)
    written = {call.kwargs["tag"]: call.kwargs["value"] for call in agent.writer.add_scalar.call_args_list}
    # One episode at 10 and three episodes at 2 gives 4, not (10 + 2) / 2.
    assert written["metrics / episode/score/count (mean)"] == pytest.approx(4.0)
    assert written["metrics / score/sum (mean)"] == pytest.approx(3.0)
    assert written["metrics / score/sum (min)"] == pytest.approx(2.0)
    assert written["metrics / score/sum (max)"] == pytest.approx(4.0)
    assert written["Reward Instant / alive (mean)"] == pytest.approx(1.0)
    assert written["Reward Total/ alive (mean)"] == pytest.approx(1.0)

    agent.writer.reset_mock()
    record({}, 3)
    agent.write_tracking_data(timestep=4, timesteps=10)
    assert all(
        call.kwargs["tag"] != "metrics / episode/score/count (mean)" for call in agent.writer.add_scalar.call_args_list
    )
    total[0], count[0] = 9.0, 1
    record({}, 4)
    total.zero_()
    count.zero_()
    agent.writer.reset_mock()
    agent.write_tracking_data(timestep=5, timesteps=10)
    written = {call.kwargs["tag"]: call.kwargs["value"] for call in agent.writer.add_scalar.call_args_list}
    assert written["metrics / episode/score/count (mean)"] == pytest.approx(9.0)

    other_agent.writer = Mock()
    other_agent.write_tracking_data(timestep=5, timesteps=10)
    other_agent.writer.add_scalar.assert_not_called()
