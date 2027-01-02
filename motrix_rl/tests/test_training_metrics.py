# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from motrix_env_core.rl.metrics import CollectedMetrics, MetricSummary
from motrix_rl.console.panel import TrainingPanelSession
from motrix_rl.log.live import MotrixLiveLogger
from motrix_rl.log.metric_buffer import env_metric_values
from motrix_rl.log.timing import TimingReport, TimingScope, TimingWindow
from motrix_rl.log.training_logger import TrainingLogger
from motrix_rl.log.training_metrics import TrainingMetrics


def test_single_record_fans_generator_to_independent_output_windows(monkeypatch):
    emitted, frames = [], []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append((self.iteration, values)))
    panel = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(panel, "_draw", lambda stats, **kwargs: frames.append(stats))
    log = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=2, reductions={"train/x": "mean"})
    phase = panel.metrics_panel(total_iterations=3, reductions=log.reductions, default_reduction=log.default_reduction)
    output = TrainingMetrics(
        [log, phase],
    )
    output.record({"train/x": (value for value in [1.0, 3.0]), "custom/z": 7.0})
    output.advance(env_steps=8)
    output.flush()
    assert frames[-1].metrics["train/x"] == 2.0
    assert not emitted
    output.record({"train/x": [5.0]})
    output.advance(env_steps=8)
    output.flush()
    assert frames[-1].metrics["train/x"] == 5.0
    assert emitted[0][0] == 2
    assert emitted[0][1]["train/x"] == 3.0
    assert emitted[0][1]["custom/z"] == 7.0
    assert emitted[0][1]["throughput/env_steps_per_s"] > 0.0
    assert frames[-1].iteration == output.iteration == 2


def test_typed_episodes_keep_independent_sink_windows(monkeypatch) -> None:
    emitted, frames = [], []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(values))
    panel = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(panel, "_draw", lambda stats: frames.append(stats))
    log = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=2, reductions={"env/gauge": "mean"})
    output = TrainingMetrics([log, panel.metrics_panel(total_iterations=3, reductions=log.reductions)])
    output.record(
        env_metric_values(CollectedMetrics(gauges={"env/gauge": 2.0}, episodes={"score": MetricSummary(4.0, 2)}))
    )
    output.advance(env_steps=4)
    output.flush()
    assert frames[-1].metrics["env/episode/score"] == 2.0
    assert not emitted
    output.record(
        env_metric_values(CollectedMetrics(gauges={"env/gauge": 4.0}, episodes={"score": MetricSummary(10.0, 1)}))
    )
    output.advance(env_steps=4)
    output.flush()
    assert frames[-1].metrics["env/episode/score"] == 10.0
    assert frames[-1].metrics["env/gauge"] == 4.0
    assert emitted[-1]["env/episode/score"] == 14.0 / 3.0
    assert emitted[-1]["env/gauge"] == 3.0
    assert set(emitted[-1]) == {
        "env/episode/score",
        "env/gauge",
        "throughput/env_steps_per_s",
        "throughput/iterations_per_s",
    }
    output.record(env_metric_values(CollectedMetrics()))
    output.flush(force=True)
    assert len(emitted) == 1
    panel.close()


def test_forced_repeat_does_not_create_system_only_log(monkeypatch):
    emitted = []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(values))
    panel = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(panel, "_draw", lambda stats, **kwargs: None)
    log = TrainingLogger("unused", MotrixLiveLogger.disabled())
    output = TrainingMetrics([log, panel.metrics_panel(total_iterations=2)], system_sink=log)
    output.record({"train/loss": 1.0})
    output.advance(env_steps=8)
    output.flush(force=True)
    output.flush(force=True)
    assert len(emitted) == 1


def test_zero_count_summary_does_not_trigger_system_sampling_or_output(monkeypatch):
    class Sampler:
        def sample(self):
            raise AssertionError("an empty summary must not trigger system sampling")

    emitted = []
    monkeypatch.setattr("motrix_rl.log.training_metrics.SystemSampler", Sampler)
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(values))
    log = TrainingLogger("unused", MotrixLiveLogger.disabled())
    output = TrainingMetrics([log], system_sink=log)
    output.record({"score": MetricSummary(0.0, 0)})
    output.flush(force=True)
    assert not emitted


def test_training_start_excludes_boot_time_from_both_output_rates(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    emitted, frames = [], []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(values))
    panel = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(panel, "_draw", lambda stats, **kwargs: frames.append(stats))
    log = TrainingLogger("unused", MotrixLiveLogger.disabled(), initial_iteration=40, initial_env_steps=400)
    output = TrainingMetrics(
        [log, panel.metrics_panel(total_iterations=100, initial_iteration=40, initial_env_steps=400)],
        initial_iteration=40,
        initial_env_steps=400,
    )
    now[0] = 60.0  # spawn/compile/barrier
    output.start()
    now[0] = 62.0
    output.record({"train/loss": 1.0})
    output.advance(iterations=2, env_steps=20)
    output.flush()
    assert emitted[0]["throughput/env_steps_per_s"] == 10.0
    assert emitted[0]["throughput/iterations_per_s"] == 1.0
    assert frames[0].elapsed_seconds == 2.0
    assert frames[0].steps_per_second == 10.0
    assert frames[0].initial_iteration == 40
    assert frames[0].iteration == 42


def test_recent_episodes_shared_between_outputs_and_survive_flushes(monkeypatch):
    emitted, frames = [], []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: emitted.append(values))
    panel = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(panel, "_draw", lambda stats, **kwargs: frames.append(stats))
    log = TrainingLogger("unused", MotrixLiveLogger.disabled(), interval=2, initial_iteration=40, initial_env_steps=400)
    output = TrainingMetrics(
        [log, panel.metrics_panel(total_iterations=50, initial_iteration=40, initial_env_steps=400)],
        initial_iteration=40,
        initial_env_steps=400,
        recent_episodes=2,
    )
    output.record_episodes([], [])
    output.advance(env_steps=4)
    output.flush()
    assert frames[-1].mean_return is None
    output.record_episodes([1.0, 3.0, 5.0], [10, 30, 50])
    output.advance(env_steps=4)
    output.flush()
    assert emitted[-1]["episode/recent_return_mean"] == frames[-1].mean_return == 4.0
    assert "episode/completed" not in emitted[-1]
    output.record_episodes([], [])
    output.advance(env_steps=4)
    output.flush(force=True)
    assert emitted[-1]["episode/recent_return_mean"] == frames[-1].mean_return == 4.0
    assert "episode/completed" not in frames[-1].metrics


class ExternalSink:
    """Independent user object: no inheritance from any framework class."""

    def __init__(self, boundary=2):
        self.iteration = 40
        self.env_steps = 400
        self.boundary = boundary
        self.values = {}
        self.outputs = []
        self.events = []
        self.started = []
        self.timings = TimingWindow()

    def record_timings(self, report):
        self.timings.record(report)

    def record(self, metrics):
        self.values.update(metrics)

    def advance(self, *, iterations=1, env_steps):
        self.iteration += iterations
        self.env_steps += env_steps

    def flush(self, *, force=False):
        if self.values and (force or self.iteration >= self.boundary):
            self.outputs.append(dict(self.values))
            self.values.clear()

    def event(self, name, *, iteration, data):
        self.events.append((name, iteration, dict(data)))

    def start(self, *, now):
        self.started.append(now)


def test_arbitrary_sinks_choose_independent_cadences_without_due_protocol():
    sampling = ExternalSink(boundary=42)
    fast = ExternalSink(boundary=0)
    output = TrainingMetrics([sampling, fast], initial_iteration=40, initial_env_steps=400)
    output.start()
    output.record({"custom/x": (value for value in (1.0, 2.0))})
    output.advance(env_steps=8)
    output.flush()
    assert not sampling.outputs and fast.outputs[0]["custom/x"] == (1.0, 2.0)
    output.advance(env_steps=8)
    assert output.iteration == 42 and output.env_steps == 416
    output.checkpoint("saved.pt", iteration=39)
    assert sampling.events == fast.events == [("checkpoint_saved", 39, {"path": "saved.pt"})]
    assert sampling.started == fast.started
    output.flush()
    assert sampling.outputs[0]["custom/x"] == (1.0, 2.0)


def test_system_observations_use_wall_clock_not_sink_output_cadence(monkeypatch):
    from motrix_rl.system_metrics import SystemStats

    now = [0.0]
    samples = []
    monkeypatch.setattr("time.monotonic", lambda: now[0])

    class Sampler:
        def sample(self):
            samples.append(now[0])
            return SystemStats(None, None, None, None, None)

    monkeypatch.setattr("motrix_rl.log.training_metrics.SystemSampler", Sampler)
    monkeypatch.setattr("motrix_rl.log.training_metrics.system_scalars", lambda stats: {"sys/cpu_percent": 12.0})
    slow, fast = ExternalSink(boundary=100), ExternalSink(boundary=0)
    output = TrainingMetrics(
        [slow, fast], initial_iteration=40, initial_env_steps=400, system_sink=slow, system_interval_seconds=2.0
    )
    for timestamp in (0.0, 0.5, 1.0, 2.0):
        now[0] = timestamp
        output.record({"custom/x": timestamp})
        output.advance(env_steps=1)
        output.flush()
    assert samples == [0.0, 2.0]
    assert len(fast.outputs) == 4 and slow.outputs == []
    output.flush(force=True)
    assert len(samples) == 2  # no new observation, no extra system-only report
    assert len(slow.outputs) == 1
    assert slow.outputs[0]["sys/cpu_percent"] == 12.0
    assert all("sys/cpu_percent" not in report for report in fast.outputs)


def test_waiting_refresh_observes_shared_zero_throughput(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    reports, frames = [], []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: reports.append(values))
    session = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(session, "_draw", lambda stats: frames.append(stats))
    log = TrainingLogger("unused", MotrixLiveLogger.disabled())
    output = TrainingMetrics([log, session.metrics_panel(total_iterations=10)])
    now[0] = 1.0
    output.advance(env_steps=10)
    output.flush()
    assert frames[-1].steps_per_second == reports[-1]["throughput/env_steps_per_s"] == 10.0
    # No new advance: waiting is sampled by the shared source, not the panel.
    now[0] = 12.0
    output.flush(force=True)
    now[0] = 23.0
    output.flush(force=True)
    assert reports[-1]["throughput/env_steps_per_s"] == frames[-1].steps_per_second == 0.0
    assert frames[-1].metrics["throughput/env_steps_per_s"] == 0.0


def test_panel_health_is_not_duplicated_but_user_sys_metrics_stay_visible(monkeypatch):
    reports, frames = [], []
    monkeypatch.setattr(TrainingLogger, "_emit", lambda self, values: reports.append(values))
    monkeypatch.setattr("motrix_rl.log.training_metrics.system_scalars", lambda stats: {"sys/cpu_percent": 12.0})
    session = TrainingPanelSession(interval_seconds=0)
    monkeypatch.setattr(session, "_draw", lambda stats: frames.append(stats))
    log = TrainingLogger("unused", MotrixLiveLogger.disabled())
    output = TrainingMetrics([log, session.metrics_panel(total_iterations=2)], system_sink=log)
    output.record({"train/loss": 1.0, "sys/custom": 7.0})
    output.advance(env_steps=4)
    output.flush()
    assert reports[0]["sys/cpu_percent"] == 12.0
    assert "sys/cpu_percent" not in frames[0].metrics
    assert frames[0].metrics["sys/custom"] == 7.0


def test_environment_fanout_preserves_typed_summaries() -> None:
    slow, fast = ExternalSink(), ExternalSink()
    output = TrainingMetrics([slow, fast])
    report = CollectedMetrics(gauges={"speed": 2.0}, episodes={"score": MetricSummary(10.0, 3)})
    output.record(env_metric_values(report))
    assert slow.values == fast.values == {"speed": 2.0, "env/episode/score": MetricSummary(10.0, 3)}
    assert slow.values["env/episode/score"] is report.episodes["score"]
    assert fast.values["env/episode/score"] is report.episodes["score"]


def test_record_materializes_generator_once_alongside_summary() -> None:
    slow, fast = ExternalSink(), ExternalSink()
    output = TrainingMetrics([slow, fast])
    samples = []

    def values():
        for value in (1.0, 3.0):
            samples.append(value)
            yield value

    summary = MetricSummary(10.0, 3)
    output.record({"loss": values(), "score": summary})
    assert samples == [1.0, 3.0]
    assert slow.values == fast.values == {"loss": (1.0, 3.0), "score": summary}
    assert slow.values["score"] is fast.values["score"] is summary


def test_timing_fanout_keeps_independent_structured_windows() -> None:
    slow, fast = ExternalSink(), ExternalSink()
    output = TrainingMetrics([slow, fast], initial_iteration=40, initial_env_steps=400)
    report = TimingReport((TimingScope("collector", 0.2, 1),))
    output.record_timings(report)
    assert slow.timings.snapshot() == fast.timings.snapshot() == report
    fast.timings.clear()
    output.record_timings(report)
    assert slow.timings.snapshot().roots[0] == TimingScope("collector", 0.4, 2)
    assert fast.timings.snapshot() == report
