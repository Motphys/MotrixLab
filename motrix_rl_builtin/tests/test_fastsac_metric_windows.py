# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from motrix_rl_builtin.fastsac.sync import train as sync_train
from test_fastsac_collector import _collector

from motrix_env_core.metrics import CollectedMetrics, EpisodeMetricBatch, MetricSummary


def test_async_reward_terms_drain_at_snapshot_and_survive_explicit_reset(monkeypatch) -> None:
    collector, _, _, _ = _collector("cpu")
    original_step = collector.env.step
    term = torch.zeros(collector.num_envs, requires_grad=True)
    step = 0
    episode_total = torch.zeros(collector.num_envs, dtype=torch.float64)
    episode_count = torch.zeros(collector.num_envs, dtype=torch.int64)
    collect = Mock(side_effect=collector.env.process_metrics)
    monkeypatch.setattr(collector.env, "process_metrics", collect)

    def metric_step(actions: torch.Tensor):
        nonlocal step
        step += 1
        result = original_step(actions)
        with torch.no_grad():
            term.fill_(step)
        result.info = {"Reward": {"alive": term}, "metrics": {"height": float(step)}}
        collector.env.metrics = {"height": float(step)}
        episode_total.zero_()
        episode_count.zero_()
        if step == 1:
            episode_total[0] = 7.0
            episode_count[0] = 1
        elif step == 2:
            episode_total[0] = 20.0
            episode_count[0] = 2
        result.episode_metrics = {"score": EpisodeMetricBatch(episode_total, episode_count)}
        if step == 3:
            result.terminated.fill_(True)
        return result

    monkeypatch.setattr(collector.env, "step", metric_step)

    def reject_host_scalar(tensor: torch.Tensor) -> float:
        raise AssertionError("Reward-term host conversion must wait for snapshot")

    try:
        with monkeypatch.context() as per_step:
            per_step.setattr(torch.Tensor, "item", reject_host_scalar)
            assert collector.step_once()
            collector.ring.commit_reads(1)
            collector.reset(*collector.env.reset())  # Discards unfinished episodes, not the reporting window.
            assert collector.step_once()
            collector.ring.commit_reads(1)
        with torch.no_grad():
            term.fill_(100)  # Borrowed environment storage cannot change recorded samples.
        collect.assert_not_called()
        first = collector.snapshot_stats()
        assert first.reward_terms == {"alive": 1.5}
        assert first.env_metrics == CollectedMetrics(gauges={"height": 2.0}, episodes={"score": MetricSummary(27.0, 3)})
        assert first.episodes == 0

        empty = collector.snapshot_stats()
        assert empty.reward_terms == {}
        assert empty.env_metrics == CollectedMetrics(gauges={"height": 2.0})
        assert collect.call_count == 2

        assert collector.step_once()
        last = collector.snapshot_stats()
        assert last.reward_terms == {"alive": 3.0}
        assert last.env_metrics == CollectedMetrics(gauges={"height": 3.0})
        assert last.mean_return == 2.0
        assert last.mean_episode_length == 2.0
        assert first.reward_terms == {"alive": 1.5}
    finally:
        collector.close()


def test_sync_reward_terms_follow_observation_windows_including_final_step(monkeypatch) -> None:
    snapshots = []
    step = 0
    term = torch.zeros(2, requires_grad=True)
    episode_total = torch.zeros(2, dtype=torch.float64)
    episode_count = torch.zeros(2, dtype=torch.int64)
    collect = Mock(side_effect=lambda: {"height": float(step)})

    def env_step(actions: torch.Tensor):
        nonlocal step
        step += 1
        episode_total.zero_()
        episode_count.zero_()
        if step == 1:
            episode_total[0] = 7.0
            episode_count[0] = 1
        elif step == 2:
            episode_total[0] = 20.0
            episode_count[0] = 2
        with torch.no_grad():
            term.copy_(torch.tensor([step - 1.0, step + 1.0]))
        return SimpleNamespace(
            obs=torch.zeros(2, 1),
            critic_obs=torch.zeros(2, 1),
            reward=torch.ones(2),
            terminated=torch.full((2,), step == 5, dtype=torch.bool),
            truncated=torch.zeros(2, dtype=torch.bool),
            info={"Reward": {"alive": term}, "metrics": {"height": float(step)}},
            episode_metrics={"score": EpisodeMetricBatch(episode_total, episode_count)},
        )

    env = SimpleNamespace(
        reset=lambda: (torch.zeros(2, 1), torch.zeros(2, 1)),
        step=env_step,
        stage_frames=lambda obs, critic_obs: SimpleNamespace(policy=obs, value_or_policy=critic_obs),
        env=SimpleNamespace(state=SimpleNamespace(process_metrics=collect)),
    )
    agent = SimpleNamespace(
        cfg=SimpleNamespace(learning_starts=100),
        device=torch.device("cpu"),
        num_envs=2,
        act_dim=1,
        global_step=0,
        set_train_mode=Mock(),
        actor=SimpleNamespace(action_scale=torch.ones(1), action_bias=torch.zeros(1)),
        rb=SimpleNamespace(extend=Mock(), _final_slot=None, num_stored=0, buffer_size=100),
    )
    context = SimpleNamespace(
        env_name="test",
        rl_cfg=None,
        sim=None,
        render=None,
        resume_from=None,
        logging=SimpleNamespace(interval=2),
        checkpoint_dir=None,
    )
    monkeypatch.setattr(sync_train.env_registry, "resolve", Mock())
    monkeypatch.setattr(sync_train.TrainingPanelSession, "open", Mock(return_value=Mock()))
    monkeypatch.setattr(sync_train, "TrainingMetrics", Mock())

    def capture_metrics(*, collector, **kwargs):
        snapshots.append((step, collector))
        return {}

    monkeypatch.setattr(sync_train, "metric_values", capture_metrics)
    trainer = sync_train.Trainer(context=context)
    training_log = SimpleNamespace(iteration=0, env_steps=0, reductions={}, default_reduction="mean")
    trainer._run_loop(
        agent,
        env,
        training_log,
        obs=torch.zeros(2, 1),
        critic_obs=torch.zeros(2, 1),
        num_iterations=5,
        save_interval=0,
        record_checkpoint=Mock(),
    )

    assert collect.call_count == 3
    assert snapshots[0][1].env_metrics.episodes["score"] == MetricSummary(27.0, 3)
    assert "score" not in snapshots[1][1].env_metrics.episodes
    assert [index for index, _ in snapshots] == [2, 4, 5]
    assert [stats.reward_terms["alive"] for _, stats in snapshots] == pytest.approx([1.5, 3.5, 5.0])
    assert [stats.env_metrics.gauges["height"] for _, stats in snapshots] == [2.0, 4.0, 5.0]
    assert [stats.episodes for _, stats in snapshots] == [0, 0, 2]
    assert snapshots[-1][1].mean_return == 5.0
    assert snapshots[-1][1].mean_episode_length == 5.0
    # Report timings use the same complete observation windows, before clearing.
    assert [stats.collector_id for _, stats in snapshots] == [0, 0, 0]
    assert [stats.diagnostics for _, stats in snapshots] == [{}, {}, {}]
    assert [tuple(root.name for root in stats.timings.roots) for _, stats in snapshots] == [
        ("collector", "learner"),
        ("collector", "learner"),
        ("collector", "learner"),
    ]
    assert [tuple(root.calls for root in stats.timings.roots) for _, stats in snapshots] == [(2, 2), (2, 2), (1, 1)]
    assert all(stats.timings.roots[1].total_s == 0.0 for _, stats in snapshots)


def test_async_sparse_reward_terms_use_apparent_samples_not_implicit_zeros(monkeypatch) -> None:
    collector, _, _, _ = _collector("cpu")
    original_step = collector.env.step
    terms = iter(({"a": torch.tensor([2.0]), "b": torch.tensor([4.0])}, {"a": torch.tensor([4.0])}, {}))

    def metric_step(actions):
        result = original_step(actions)
        result.info = {"Reward": next(terms), "metrics": {}}
        return result

    monkeypatch.setattr(collector.env, "step", metric_step)
    try:
        for _ in range(3):
            assert collector.step_once()
            collector.ring.commit_reads(1)
        assert collector.snapshot_stats().reward_terms == {"a": 3.0, "b": 4.0}
        assert collector.snapshot_stats().reward_terms == {}
    finally:
        collector.close()
