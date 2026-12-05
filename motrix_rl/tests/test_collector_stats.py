# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math
import pickle

import pytest
import torch

from motrix_rl.console.panel import TimingNode
from motrix_rl.log.collector_stats import CollectorStats, CollectorStatsTracker


def test_collector_snapshot_round_trips_across_process_serialization() -> None:
    snapshot = CollectorStats(
        collector_id=2,
        episodes=10,
        mean_return=None,
        mean_episode_length=None,
        reward_terms={"alive": 0.5},
        env_metrics={"height": 0.9},
        diagnostics={"policy_lag": 3.0},
        timings=(TimingNode("env_step", 2.0, (TimingNode("physics", 1.0),)),),
    )
    restored = pickle.loads(pickle.dumps(snapshot))
    assert restored == snapshot
    assert restored.env_metrics is not snapshot.env_metrics


def test_tracker_retains_recent_episodes_but_resets_report_windows() -> None:
    tracker = CollectorStatsTracker(3, num_envs=2, device=torch.device("cpu"), recent_episodes=2)
    assert tracker.snapshot().mean_return is None
    tracker.add_episodes([1.0, 3.0, 5.0], [10, 30, 50])
    tracker.record_reward_terms({"a": 2.0, "b": 4.0})
    tracker.record_reward_terms({"a": 4.0})
    env = {"height": 0.5}
    tracker.set_env_metrics(env)
    tracker.set_diagnostics({"lag": 2.0})
    env["height"] = 9.0
    tracker.record_timings({"collect": 0.010, "sync": 0.004})
    tracker.record_timings({"collect": 0.020, "sync": 0.0})
    first = tracker.snapshot()
    assert first.collector_id == 3 and first.episodes == 3
    assert first.mean_return == 4.0 and first.mean_episode_length == 40.0
    assert first.reward_terms == {"a": 3.0, "b": 2.0}
    durations = {node.name: node.duration_ms for node in first.timings}
    assert durations["collect"] == pytest.approx(15.0)
    assert durations["sync"] == pytest.approx(2.0)  # denominator includes skipped polls
    second = tracker.snapshot()
    assert second.episodes == first.episodes and second.mean_return == first.mean_return
    assert second.reward_terms == {}
    assert second.env_metrics == {"height": 0.5} and second.diagnostics == {"lag": 2.0}
    assert all(node.duration_ms == 0.0 for node in second.timings)
    tracker.set_env_metrics({"height": 1.0})
    assert first.env_metrics == {"height": 0.5}
    assert first.reward_terms == {"a": 3.0, "b": 2.0}


def test_episode_boundaries_metrics_and_borrowed_rewards() -> None:
    stats = CollectorStatsTracker(0, num_envs=2, device=torch.device("cpu"))
    rewards = torch.tensor([1.0, 10.0], requires_grad=True)
    stats.record_step(
        rewards,
        torch.tensor([False, True]),
        reward_terms={"alive": torch.tensor([1.0, 3.0])},
        metrics={"error": 3.0},
    )
    torch.testing.assert_close(rewards, torch.tensor([1.0, 10.0]))
    first = stats.snapshot()
    assert first.episodes == 1 and first.mean_return == 10.0 and first.mean_episode_length == 1.0
    assert first.reward_terms == {"alive": 2.0} and first.env_metrics == {"error": 3.0}
    # Snapshot does not reset unfinished env 0; done env 1 starts a fresh episode.
    stats.record_step(torch.tensor([2.0, 20.0]), torch.tensor([True, True]), reward_terms={}, metrics={})
    second = stats.snapshot()
    assert second.episodes == 3 and second.mean_return == 11.0
    assert second.mean_episode_length == 4.0 / 3.0
    assert second.reward_terms == {} and second.env_metrics == {}


def test_explicit_partial_and_full_reset_discard_unfinished_returns() -> None:
    stats = CollectorStatsTracker(0, num_envs=2, device=torch.device("cpu"))
    stats.record_step(torch.tensor([100.0, 200.0]), torch.tensor([False, False]), reward_terms={}, metrics={})
    stats.reset(torch.tensor([0]))
    stats.record_step(torch.tensor([1.0, 2.0]), torch.tensor([True, True]), reward_terms={}, metrics={})
    snapshot = stats.snapshot()
    assert snapshot.mean_return == 101.5 and snapshot.mean_episode_length == 1.5
    stats.record_step(torch.tensor([9.0, 9.0]), torch.tensor([False, False]), reward_terms={}, metrics={})
    stats.reset()
    stats.record_step(torch.tensor([1.0, 1.0]), torch.tensor([True, True]), reward_terms={}, metrics={})
    snapshot = stats.snapshot()
    assert snapshot.episodes == 4 and snapshot.mean_return == 51.25


def test_episode_delta_drain_is_independent_of_snapshot_and_reset() -> None:
    stats = CollectorStatsTracker(0, num_envs=1, device=torch.device("cpu"), collect_episode_deltas=True)
    stats.record_step(
        torch.tensor([2.0]), torch.tensor([True]), reward_terms={"bool": torch.tensor([True])}, metrics={"height": 0.9}
    )
    assert stats.snapshot().env_metrics == {"height": 0.9}
    stats.reset()
    delta = stats.take_episodes()
    assert delta.returns == (2.0,) and delta.lengths == (1,)
    assert stats.take_episodes().returns == ()
    assert stats.snapshot().episodes == 1


def test_snapshot_only_tracker_does_not_accumulate_delta_history() -> None:
    stats = CollectorStatsTracker(0, num_envs=1, device=torch.device("cpu"))
    stats.add_episodes([2.0], [3])
    assert stats.snapshot().episodes == 1
    assert stats.take_episodes().returns == ()


@pytest.mark.parametrize("num_envs", [3, 110])
def test_device_episode_history_matches_host_across_snapshots(num_envs):
    from motrix_rl.console.data import EpisodeWindow
    from motrix_rl.log.tensor_window import DeviceEpisodeHistory

    ids = torch.arange(num_envs)
    device_history = DeviceEpisodeHistory(num_envs, ids.device)
    host = EpisodeWindow()
    for step, done in enumerate((ids < 0, ids % 2 == 0, ids >= 0, ids % 3 == 1, ids < 0)):
        returns = (ids + step * num_envs).float()
        lengths = (ids % 7 + step + 1).float()
        device_history.append(returns, lengths, done)
        host.add(returns[done].tolist(), lengths[done].tolist())
        mean_return, mean_length, episodes = device_history.summary()
        expected = host.snapshot()
        assert episodes == expected.episodes
        if episodes:
            assert mean_return == pytest.approx(expected.mean_return)
            assert mean_length == pytest.approx(expected.mean_length)
        else:
            assert math.isnan(mean_return) and math.isnan(mean_length)
