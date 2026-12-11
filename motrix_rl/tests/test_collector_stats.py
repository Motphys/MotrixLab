# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math
import pickle

import pytest
import torch

from motrix_rl.log.collector_stats import CollectorStats, CompletedEpisodes, EpisodeStats, EpisodeStatsTracker
from motrix_rl.log.timing import TimingReport, TimingScope

_TRACKER_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")],
    ),
]


def test_collector_snapshot_round_trips_across_process_serialization() -> None:
    snapshot = CollectorStats(
        collector_id=2,
        episodes=10,
        mean_return=None,
        mean_episode_length=None,
        reward_terms={"alive": 0.5},
        env_metrics={"height": 0.9},
        diagnostics={"policy_lag": 3.0},
        timings=TimingReport((TimingScope("env_step", 0.002, 1, (TimingScope("physics", 0.001, 1),)),)),
    )
    restored = pickle.loads(pickle.dumps(snapshot))
    assert restored == snapshot
    assert restored.env_metrics is not snapshot.env_metrics


def test_tracker_counts_all_episodes_and_retains_recent_window() -> None:
    tracker = EpisodeStatsTracker(num_envs=2, device=torch.device("cpu"), recent_episodes=2)
    assert tracker.snapshot() == EpisodeStats(episodes=0, mean_return=None, mean_episode_length=None)
    tracker.add_episodes([1.0, 3.0, 5.0], [10, 30, 50])
    first = tracker.snapshot()
    assert first == EpisodeStats(episodes=3, mean_return=4.0, mean_episode_length=40.0)
    assert tracker.snapshot() == first
    tracker.add_episodes([7.0], [70])
    assert tracker.snapshot() == EpisodeStats(episodes=4, mean_return=6.0, mean_episode_length=60.0)
    assert first == EpisodeStats(episodes=3, mean_return=4.0, mean_episode_length=40.0)


def test_episode_boundaries_preserve_borrowed_rewards_and_unfinished_returns() -> None:
    stats = EpisodeStatsTracker(num_envs=2, device=torch.device("cpu"))
    rewards = torch.tensor([1.0, 10.0], requires_grad=True)
    stats.record_step(
        rewards,
        torch.tensor([False, True]),
    )
    torch.testing.assert_close(rewards, torch.tensor([1.0, 10.0]))
    first = stats.snapshot()
    assert first == EpisodeStats(episodes=1, mean_return=10.0, mean_episode_length=1.0)
    # Snapshot does not reset unfinished env 0; done env 1 starts a fresh episode.
    stats.record_step(torch.tensor([2.0, 20.0]), torch.tensor([True, True]))
    second = stats.snapshot()
    assert second.episodes == 3 and second.mean_return == 11.0
    assert second.mean_episode_length == 4.0 / 3.0


def test_explicit_partial_and_full_reset_discard_unfinished_returns() -> None:
    stats = EpisodeStatsTracker(num_envs=2, device=torch.device("cpu"))
    stats.record_step(torch.tensor([100.0, 200.0]), torch.tensor([False, False]))
    stats.reset(torch.tensor([0]))
    stats.record_step(torch.tensor([1.0, 2.0]), torch.tensor([True, True]))
    snapshot = stats.snapshot()
    assert snapshot.mean_return == 101.5 and snapshot.mean_episode_length == 1.5
    stats.record_step(torch.tensor([9.0, 9.0]), torch.tensor([False, False]))
    stats.reset()
    stats.record_step(torch.tensor([1.0, 1.0]), torch.tensor([True, True]))
    snapshot = stats.snapshot()
    assert snapshot.episodes == 4 and snapshot.mean_return == 51.25


@pytest.mark.parametrize("device", _TRACKER_DEVICES)
@pytest.mark.parametrize("snapshot_first", [False, True])
def test_episode_delta_drain_is_independent_of_snapshot_and_reset(device: str, snapshot_first: bool) -> None:
    stats = EpisodeStatsTracker(num_envs=1, device=torch.device(device), collect_episode_deltas=True)
    stats.record_step(torch.tensor([2.0], device=device), torch.tensor([True], device=device))
    expected = EpisodeStats(episodes=1, mean_return=2.0, mean_episode_length=1.0)
    if snapshot_first:
        assert stats.snapshot() == expected
    stats.reset()
    assert stats.take_episodes() == CompletedEpisodes(returns=(2.0,), lengths=(1,))
    assert stats.snapshot() == expected
    assert stats.take_episodes() == CompletedEpisodes(returns=(), lengths=())
    assert stats.snapshot() == expected


@pytest.mark.parametrize("device", _TRACKER_DEVICES)
def test_deferred_episode_values_order_ownership_and_reset(device: str) -> None:
    stats = EpisodeStatsTracker(num_envs=2, device=torch.device(device), collect_episode_deltas=True)
    rewards = torch.tensor([1.0, 10.0], device=device)
    done = torch.tensor([False, True], device=device)
    stats.record_step(rewards, done)
    torch.testing.assert_close(rewards, torch.tensor([1.0, 10.0], device=device))
    torch.testing.assert_close(done, torch.tensor([False, True], device=device))
    # Environment outputs may be reused immediately after record_step.
    rewards.copy_(torch.tensor([2.0, 20.0], device=device))
    done.fill_(True)
    stats.record_step(rewards, done)
    stats.reset()
    first = stats.snapshot()
    assert first.episodes == 3 and first.mean_return == 11.0
    assert first.mean_episode_length == pytest.approx(4.0 / 3.0)
    delta = stats.take_episodes()
    assert delta.returns == (10.0, 3.0, 20.0) and delta.lengths == (1, 2, 1)
    assert stats.take_episodes().returns == ()
    assert stats.snapshot().mean_return == first.mean_return
    stats.record_step(rewards, done)
    assert stats.take_episodes().returns == (2.0, 20.0)
    assert stats.snapshot().episodes == 5


@pytest.mark.parametrize("device", _TRACKER_DEVICES)
@pytest.mark.parametrize("collect_deltas", [False, True])
def test_recorded_episodes_retain_only_recent_window(device: str, collect_deltas: bool) -> None:
    stats = EpisodeStatsTracker(num_envs=3, device=torch.device(device), collect_episode_deltas=collect_deltas)
    done = torch.ones(3, dtype=torch.bool, device=device)
    for step in range(40):
        rewards = torch.arange(step * 3, step * 3 + 3, dtype=torch.float32, device=device)
        stats.record_step(rewards, done)
    snapshot = stats.snapshot()
    assert snapshot.episodes == 120
    assert snapshot.mean_return == 69.5  # Last 100 of 0..119, in step/env order.
    assert snapshot.mean_episode_length == 1.0
    delta = stats.take_episodes()
    assert delta.returns == (tuple(float(i) for i in range(120)) if collect_deltas else ())
    assert stats.snapshot().mean_return == 69.5


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_record_step_defers_completed_episode_host_consumption() -> None:
    stats = EpisodeStatsTracker(num_envs=2, device=torch.device("cuda"), collect_episode_deltas=True)
    rewards = torch.tensor([1.0, 2.0], device="cuda")
    done = torch.tensor([False, False], device="cuda")
    completed = torch.tensor([False, True], device="cuda")
    # PyTorch raises on CUDA operations that synchronize with the host. In
    # particular, this catches nonzero and scalar/list conversion on the step.
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        stats.record_step(rewards, done)
        stats.record_step(rewards, completed)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert stats.take_episodes().returns == (4.0,)


def test_snapshot_only_tracker_does_not_accumulate_delta_history() -> None:
    stats = EpisodeStatsTracker(num_envs=1, device=torch.device("cpu"))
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
