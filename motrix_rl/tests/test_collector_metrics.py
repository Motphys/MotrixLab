# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import torch

from motrix_env_core.rl.metrics import CollectedMetrics, EpisodeMetricBatch, MetricSummary
from motrix_rl.log.collector_metrics import CollectorMetrics
from motrix_rl.log.metric_buffer import env_metric_values


def test_report_streams_drain_independently_and_own_borrowed_metrics() -> None:
    metrics = CollectorMetrics(num_envs=2, device=torch.device("cpu"), collect_episode_deltas=True)
    total = torch.tensor([4.0, 0.0], dtype=torch.float64)
    count = torch.tensor([1, 0])
    metrics.record_step(
        reward=torch.tensor([1.0, 2.0]),
        done=torch.tensor([True, False]),
        reward_terms={"alive": torch.tensor([2.0, 4.0])},
        episode_metrics={"score": EpisodeMetricBatch(total, count)},
    )
    total.zero_()
    count.zero_()
    assert metrics.collect_reward_terms() == {"alive": 3.0}
    first = metrics.take_episodes()
    assert first.returns == (1.0,)
    assert first.lengths == (1,)
    metrics.record_step(
        reward=torch.tensor([3.0, 5.0]),
        done=torch.tensor([False, True]),
        reward_terms={"alive": torch.tensor([6.0, 8.0])},
        episode_metrics={"score": EpisodeMetricBatch(torch.tensor([0.0, 10.0]), torch.tensor([0, 1]))},
    )
    report = metrics.collect_env({"speed": 2.0})
    assert report == CollectedMetrics(gauges={"speed": 2.0}, episodes={"score": MetricSummary(14.0, 2)})
    assert metrics.collect_env({}) == CollectedMetrics()
    assert metrics.collect_reward_terms() == {"alive": 7.0}
    assert metrics.collect_reward_terms() == {}
    second = metrics.take_episodes()
    assert second.returns == (7.0,)
    assert second.lengths == (2,)
    snapshot = metrics.snapshot_episodes()
    assert snapshot.episodes == 2
    assert snapshot.mean_return == 4.0
    assert snapshot.mean_episode_length == 1.5


def test_reset_discards_unfinished_returns_without_draining_pending_reports() -> None:
    metrics = CollectorMetrics(num_envs=2, device=torch.device("cpu"), collect_episode_deltas=True)
    metrics.record_step(
        reward=torch.tensor([2.0, 9.0]),
        done=torch.tensor([True, False]),
        reward_terms={"term": torch.ones(2)},
        episode_metrics={"score": EpisodeMetricBatch(torch.tensor([6.0, 0.0]), torch.tensor([1, 0]))},
    )
    metrics.reset_episodes(torch.tensor([1]))
    metrics.record_step(
        reward=torch.tensor([3.0, 4.0]),
        done=torch.tensor([False, True]),
        reward_terms={"term": torch.full((2,), 3.0)},
        episode_metrics={},
    )
    completed = metrics.take_episodes()
    assert completed.returns == (2.0, 4.0)
    assert completed.lengths == (1, 1)
    assert metrics.collect_reward_terms() == {"term": 2.0}
    assert metrics.collect_env({}).episodes == {"score": MetricSummary(6.0, 1)}


def test_environment_log_adaptation_prefixes_gauges_without_reducing_summaries() -> None:
    summary = MetricSummary(14.0, 3)
    report = CollectedMetrics(gauges={"step/value": 2.0}, episodes={"score": summary})
    values = env_metric_values(report, gauge_prefix="env/")
    assert values == {"env/step/value": 2.0, "env/episode/score": summary}
    assert values["env/episode/score"] is summary
    assert report.gauges == {"step/value": 2.0}


def test_record_keeps_reward_and_episode_diagnostics_on_device_until_drain(monkeypatch) -> None:
    metrics = CollectorMetrics(num_envs=2, device=torch.device("cpu"))

    def unexpected_item(self):
        raise AssertionError("diagnostic recording must not extract host scalars")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", unexpected_item)
        metrics.record_step(
            reward=torch.ones(2),
            done=torch.zeros(2, dtype=torch.bool),
            reward_terms={"alive": torch.tensor([2.0, 4.0])},
            episode_metrics={"score": EpisodeMetricBatch(torch.tensor([6.0, 0.0]), torch.tensor([1, 0]))},
        )
    assert metrics.collect_reward_terms() == {"alive": 3.0}
    assert metrics.collect_env({}).episodes == {"score": MetricSummary(6.0, 1)}
