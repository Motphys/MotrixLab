# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math
from unittest.mock import Mock

import pytest
import torch.utils.tensorboard

from motrix_env_core.rl.metrics import CollectedMetrics, MetricSummary
from motrix_rl.log.live import MotrixLiveLogger
from motrix_rl.log.metric_buffer import env_metric_values
from motrix_rl.log.training_logger import TrainingLogger


class _Live(MotrixLiveLogger):
    """An enabled live logger that keeps what it is sent."""

    def __init__(self):
        super().__init__("run-1")
        self.sent = []

    @property
    def enabled(self):
        return True

    def scalars(self, values, step, *, env_steps=None):
        self.sent.append(("scalars", dict(values), step, env_steps))

    def event(self, name, step=None, **data):
        self.sent.append(("event", name, step, data))


@pytest.fixture
def tensorboard(monkeypatch):
    writer = Mock()
    factory = Mock(return_value=writer)
    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", factory)
    return factory, writer


def test_record_flush_routes_by_constructor_policy(tmp_path, tensorboard):
    factory, writer = tensorboard
    live = _Live()
    log = TrainingLogger(tmp_path, live, live_only_prefixes=("sys/",))
    log.record({"train/qf_loss": 0.5, "sys/cpu_percent": 12.0})
    log.advance(iterations=7, env_steps=56)
    log.flush()
    factory.assert_called_once_with(log_dir=str(tmp_path))
    writer.add_scalar.assert_called_once_with("train/qf_loss", 0.5, 7)
    assert live.sent == [("scalars", {"train/qf_loss": 0.5, "sys/cpu_percent": 12.0}, 7, 56)]


def test_tensorboard_opens_on_the_first_scalars_only(tmp_path, tensorboard):
    factory, writer = tensorboard
    live = _Live()
    log = TrainingLogger(tmp_path, live)

    log.event("run_started", iteration=0, data={})
    log.close()

    factory.assert_not_called()  # a run that never logged leaves no event file
    assert live.sent == [("event", "run_started", 0, {})]


def test_close_closes_tensorboard_once_and_never_raises(tmp_path, tensorboard):
    _, writer = tensorboard
    writer.close.side_effect = OSError("disk gone")
    log = TrainingLogger(tmp_path, _Live())
    log.record({"a": 1.0})
    log.flush(force=True)

    log.close()
    log.close()

    writer.close.assert_called_once_with()


def test_live_still_gets_scalars_without_tensorboard(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", Mock(side_effect=ImportError("no tensorboard")))
    live = _Live()
    log = TrainingLogger(tmp_path, live)

    log.record({"a": 1.0})
    log.flush(force=True)
    log.advance(env_steps=2)
    log.record({"a": 2.0})
    log.flush()

    assert [sent[1] for sent in live.sent] == [{"a": 1.0}, {"a": 2.0}]


def test_disabled_live_writes_tensorboard_only(tmp_path, tensorboard):
    _, writer = tensorboard
    log = TrainingLogger(tmp_path, MotrixLiveLogger.disabled())

    log.record({"a": 1.0})
    log.flush(force=True)
    log.event("run_started", iteration=0, data={})

    writer.add_scalar.assert_called_once_with("a", 1.0, 0)
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def output(monkeypatch):
    calls = []
    monkeypatch.setattr(
        TrainingLogger,
        "_emit",
        lambda self, values, **kw: calls.append((values, self.iteration, {"env_steps": self.env_steps})),
    )
    return TrainingLogger("unused", MotrixLiveLogger.disabled()), calls


def test_means_weight_samples_not_calls_and_last_uses_newest(output) -> None:
    _, calls = output
    window = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=3, reductions={"reward": "mean"})
    window.record({"reward": [1.0]})
    window.record({"loss": 10.0})
    window.advance(iterations=1 - window.iteration, env_steps=4 - window.env_steps)
    window.flush()
    assert not calls
    window.record({"reward": [3.0, 5.0]})
    window.record({"loss": [20.0, 30.0]})
    window.advance(iterations=3 - window.iteration, env_steps=12 - window.env_steps)
    window.flush()
    assert calls == [({"reward": 3.0, "loss": 30.0}, 3, {"env_steps": 12})]
    window.advance(iterations=3 - window.iteration, env_steps=12 - window.env_steps)
    window.flush(force=True)
    assert len(calls) == 1  # no duplicate empty window
    window.record({"loss": 2.0})
    window.record({"reward": []})
    window.advance(iterations=6 - window.iteration, env_steps=24 - window.env_steps)
    window.flush()
    assert calls[-1][0] == {"loss": 2.0}  # old/empty keys are not repeated


def test_episode_increments_merge_across_reports_until_successful_flush(output) -> None:
    _, calls = output
    window = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=3)
    window.record(env_metric_values(CollectedMetrics(episodes={"score": MetricSummary(4.0, 2)})))
    window.advance(iterations=1, env_steps=4)
    window.flush()
    assert not calls
    window.record(env_metric_values(CollectedMetrics(episodes={"score": MetricSummary(10.0, 1)})))
    window.record({"loss": 3.0})
    window.advance(iterations=2, env_steps=8)
    window.flush()
    assert calls == [({"env/episode/score": 14.0 / 3.0, "loss": 3.0}, 3, {"env_steps": 12})]
    window.record({"loss": 5.0})
    window.advance(iterations=3, env_steps=12)
    window.flush()
    assert calls[-1] == ({"loss": 5.0}, 6, {"env_steps": 24})


def test_force_flushes_unaligned_resume_step(output) -> None:
    _, calls = output
    window = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=4, initial_iteration=100)
    window.record({"x": 1.0})
    window.advance(iterations=101 - window.iteration, env_steps=404 - window.env_steps)
    window.flush()
    assert not calls
    window.advance(iterations=101 - window.iteration, env_steps=404 - window.env_steps)
    window.flush(force=True)
    assert calls[0][1] == 101


@pytest.mark.parametrize("interval", [0, -1])
def test_nonpositive_interval_outputs_each_step(output, interval) -> None:
    _, calls = output
    window = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=interval)
    window.record({"x": 1.0})
    window.advance(iterations=1 - window.iteration, env_steps=4 - window.env_steps)
    window.flush()
    assert len(calls) == 1


def test_reductions_are_copied_and_validated_at_construction(output) -> None:
    _, calls = output
    reductions = {"x": "mean"}
    window = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=1, reductions=reductions)
    reductions["x"] = "last"
    window.record({"x": [2.0, 4.0]})
    window.advance(iterations=1 - window.iteration, env_steps=1 - window.env_steps)
    window.flush()
    assert calls[0][0] == {"x": 3.0}
    with pytest.raises(ValueError, match="Unsupported metric reduction"):
        TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=1, reductions={"x": "sum"})


def test_failed_output_retains_window(output, monkeypatch) -> None:
    _, calls = output
    window = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=1, default_reduction="mean")
    window.record({"x": 2.0})
    window.record(env_metric_values(CollectedMetrics(episodes={"score": MetricSummary(4.0, 2)})))
    original = TrainingLogger._emit

    def fail(self, values, **kwargs):
        raise RuntimeError("sink failed")

    monkeypatch.setattr(TrainingLogger, "_emit", fail)
    with pytest.raises(RuntimeError, match="sink failed"):
        window.advance(iterations=1 - window.iteration, env_steps=1 - window.env_steps)
        window.flush()
    monkeypatch.setattr(TrainingLogger, "_emit", original)
    window.advance(iterations=1 - window.iteration, env_steps=1 - window.env_steps)
    window.flush()
    assert calls[0][0] == {"x": 2.0, "env/episode/score": 2.0}


def test_events_do_not_consume_or_flush_buffered_window(tmp_path, tensorboard):
    _, writer = tensorboard
    live = _Live()
    log = TrainingLogger(tmp_path, live, interval=10, reductions={"mean": "mean"})
    log.record({"mean": [2.0, 4.0], "loss": 1.0})
    log.advance(iterations=3, env_steps=12)
    log.event("checkpoint_saved", iteration=log.iteration, data={})
    log.flush()
    assert live.sent == [("event", "checkpoint_saved", 3, {})]
    log.advance(iterations=7, env_steps=28)
    log.flush()
    assert live.sent[-1] == ("scalars", {"mean": 3.0, "loss": 1.0}, 10, 40)
    assert writer.add_scalar.call_count == 2


def test_record_and_close_never_implicitly_output_pending_samples(tmp_path, tensorboard):
    factory, _ = tensorboard
    live = _Live()
    log = TrainingLogger(tmp_path, live)
    log.record({"loss": 2.0})
    log.close()
    factory.assert_not_called()
    assert live.sent == []


def test_progress_baseline_zero_delta_and_historical_events(tmp_path, tensorboard):
    live = _Live()
    log = TrainingLogger(tmp_path, live, initial_iteration=100, initial_env_steps=1000)
    log.advance(iterations=0, env_steps=0)
    log.event("current", iteration=log.iteration, data={})
    log.advance(iterations=3, env_steps=24)
    log.event("historical", iteration=99, data={})
    log.record({"x": 1.0})
    log.flush(force=True)
    assert live.sent == [
        ("event", "current", 100, {}),
        ("event", "historical", 99, {}),
        ("scalars", {"x": 1.0}, 103, 1024),
    ]
    with pytest.raises(ValueError, match="nonnegative"):
        log.advance(iterations=-1, env_steps=0)
    assert (log.iteration, log.env_steps) == (103, 1024)


def test_due_has_no_output_or_boundary_side_effects(tmp_path, tensorboard):
    factory, _ = tensorboard
    log = TrainingLogger(tmp_path, _Live(), interval=3)
    assert not log.due()
    log.advance(iterations=5, env_steps=20)
    assert log.due() and log.due()
    log.flush()  # empty output must not consume boundary
    assert log.due()
    factory.assert_not_called()
    log.record({"x": 1.0})
    log.flush()
    assert not log.due()


def test_missing_samples_omitted_but_real_nonfinite_values_preserved(tmp_path, tensorboard):
    _, writer = tensorboard
    live = _Live()
    log = TrainingLogger(tmp_path, live, reductions={"missing": "mean"})
    log.record({"missing": [], "diverged": math.nan})
    log.advance(env_steps=4)
    log.flush()
    writer.add_scalar.assert_called_once()
    assert writer.add_scalar.call_args.args[0] == "diverged"
    assert math.isnan(live.sent[0][1]["diverged"])


def test_live_only_output_does_not_open_tensorboard(tmp_path, tensorboard):
    factory, _ = tensorboard
    live = _Live()
    log = TrainingLogger(tmp_path, live, live_only_prefixes=("sys/",))
    log.record({"sys/cpu_percent": 1.0})
    log.advance(env_steps=4)
    log.flush()
    factory.assert_not_called()
    assert live.sent[0][1] == {"sys/cpu_percent": 1.0}
