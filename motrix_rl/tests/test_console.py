# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
from collections.abc import Iterator
from typing import Any

import pytest
from rich.console import Console

import motrix_rl.console.panel as console_module
from motrix_rl.console import TrainingPanelSession, TrainingPanelStats, format_training_panel, render_training_panel
from motrix_rl.console.boot import BootWorker
from motrix_rl.console.panel import TimingNode, _compact_metric_value, _format_memory, _format_value
from motrix_rl.system_metrics import CpuLoad, MemoryUsage


def test_training_panel_session_submits_and_closes(monkeypatch) -> None:
    rendered = []
    monkeypatch.setattr(console_module, "open_training_live", lambda: (None, None))
    monkeypatch.setattr(console_module, "emit_training_panel", lambda live, stats, **kwargs: rendered.append(stats))
    session = TrainingPanelSession.open(title="test", interval_seconds=60.0)
    phase = session.metrics_panel(total_iterations=100)
    stats = _panel_stats()
    phase._emit(stats)
    session.close()
    session.close()
    assert rendered[0] is stats
    assert rendered[-1].iteration == 0  # close flushes the active metric counters


def test_format_value_uses_fixed_notation_for_regular_floats() -> None:
    assert _format_value(0.0) == "0.000"
    assert _format_value(0.001) == "0.001"
    assert _format_value(-12.3456, signed=True) == "-12.346"


def test_format_value_uses_scientific_notation_for_small_floats() -> None:
    assert _format_value(0.0003623) == "3.623e-04"
    assert _format_value(-0.00002, precision=4, signed=True) == "-2.0000e-05"


def test_format_value_uses_scientific_notation_for_large_floats() -> None:
    assert _format_value(1_000_000.0) == "1.000e+06"
    assert _format_value(-1_234_567.0, signed=True) == "-1.235e+06"


@pytest.mark.parametrize("rich", [False, True])
@pytest.mark.parametrize(
    ("rate", "warming", "expected"),
    [(None, False, "measuring…"), (None, True, "warming up"), (0.0, False, "0 env-steps/s")],
)
def test_throughput_distinguishes_missing_measurement_from_replay_warmup(rich, rate, warming, expected):
    stats = _panel_stats(steps_per_second=rate, iterations_per_second=rate, warming=warming)
    if rich:
        console = Console(width=120, force_terminal=False)
        with console.capture() as capture:
            console.print(render_training_panel(stats))
        text = capture.get()
    else:
        text = format_training_panel(stats)
    assert expected in text
    if not warming:
        assert "warming up" not in text


def test_timing_summary_displays_arbitrary_roots_without_role_aggregation() -> None:
    stats = _panel_stats(
        timings=(
            TimingNode("simulation", 12.5),
            TimingNode("optimizer[0]", 3.0),
            TimingNode("optimizer[1]", 7.0),
            TimingNode("[red]literal[/]", None),
        )
    )
    text = _render_panel(stats, width=240)
    assert "simulation 12.500 ms" in text
    assert "optimizer[0] 3.000 ms" in text
    assert "optimizer[1] 7.000 ms" in text
    assert "[red]literal[/] —" in text
    assert "Collect" not in text and "Learn" not in text


def test_format_training_panel_groups_timing_metrics() -> None:
    stats = TrainingPanelStats(
        iteration=1,
        total_iterations=10,
        steps_per_second=100.0,
        elapsed_seconds=1.0,
        mean_return=0.0,
        mean_episode_length=0.0,
        buffer_size=0,
        buffer_capacity=1,
        learn_percent=0.0,
        timings=(TimingNode("collector", None, (TimingNode("wait_ms", 4.0), TimingNode("env_step_ms", 1.5))),),
    )

    panel = format_training_panel(stats)

    assert "collector" in panel
    assert "wait_ms 4.000" in panel
    assert "env_step_ms 1.500" in panel
    assert "collector_wait_ms" not in panel
    assert "collect 2.0ms" not in panel  # standalone timing row suppressed for tree panels


def test_format_training_panel_renders_nested_timing_nodes_as_tree() -> None:
    stats = TrainingPanelStats(
        iteration=1,
        total_iterations=10,
        steps_per_second=100.0,
        elapsed_seconds=1.0,
        mean_return=0.0,
        mean_episode_length=0.0,
        buffer_size=0,
        buffer_capacity=1,
        learn_percent=0.0,
        timings=(
            TimingNode(
                "learner(ms)",
                None,
                (
                    TimingNode("drain", 0.5),
                    TimingNode("update", 3.0, (TimingNode("critic_alpha", 2.0), TimingNode("actor", 1.0))),
                ),
            ),
        ),
    )

    panel = format_training_panel(stats)

    assert "drain 0.500" in panel
    assert "└─ update 3.000 ms" in panel
    assert "      ├─ critic_alpha 2.000 ms   —" in panel
    assert "      └─ actor 1.000 ms   —" in panel


@pytest.mark.parametrize("rich", [False, True])
def test_timing_names_preserve_rank_and_literal_brackets(rich: bool) -> None:
    stats = _panel_stats(
        timings=(
            TimingNode("learner[0]", 1.0, (TimingNode("update[0]", 0.5),)),
            TimingNode("learner[1]", 2.0, (TimingNode("[magenta]literal[/]", 1.0),)),
        )
    )
    text = _render_panel(stats, view="timing") if rich else format_training_panel(stats)
    for name in ("learner[0]", "learner[1]", "update[0]", "[magenta]literal[/]"):
        assert name in text


def test_format_training_panel_shows_cpu_load_with_explicit_topology() -> None:
    stats = TrainingPanelStats(
        iteration=1,
        total_iterations=10,
        steps_per_second=100.0,
        elapsed_seconds=1.0,
        mean_return=0.0,
        mean_episode_length=0.0,
        buffer_size=0,
        buffer_capacity=1,
        learn_percent=0.0,
        cpu_load=CpuLoad(
            utilization_percent=50.0,
            used_logical_cpus=16.0,
            logical_cpu_count=32,
            physical_core_count=16,
            iowait_percent=1.5,
            steal_percent=0.25,
        ),
    )

    panel = format_training_panel(stats)

    assert "cpu  50.0% (16.0/32T, 16C)" in panel
    assert "iowait 1.5%" in panel
    assert "steal 0.2%" in panel


def _panel_stats(**overrides: Any) -> TrainingPanelStats:
    values: dict[str, Any] = dict(
        iteration=2,
        total_iterations=10,
        steps_per_second=100.0,
        elapsed_seconds=1.0,
        mean_return=1.5,
        mean_episode_length=8.0,
        buffer_size=512,
        buffer_capacity=100_000,
        learn_percent=50.0,
    )
    values.update(overrides)
    return TrainingPanelStats(**values)


def _render_panel(stats: TrainingPanelStats, *, view: str = "overview", width: int = 200) -> str:
    console = Console(width=width)
    with console.capture() as capture:
        console.print(render_training_panel(stats, view=view))
    return capture.get()


def test_render_training_panel_overview_keeps_timing_tree_hidden() -> None:
    stats = _panel_stats(
        timings=(
            TimingNode(
                "collector",
                2.0,
                (
                    TimingNode("env_step", 1.0),
                    TimingNode("sync", 0.5, (TimingNode("weights", 0.25),)),
                ),
            ),
            TimingNode("learner", 3.0, (TimingNode("update", 3.0, (TimingNode("critic", 2.0),)),)),
        ),
    )

    panel = _render_panel(stats)

    assert "Run progress" in panel
    assert "Episode stats" in panel
    assert "Throughput" in panel
    # run-progress card carries elapsed and remaining-time estimate
    assert "elapsed" in panel
    assert "left" in panel
    assert "System health" in panel
    # per-stage timing belongs to the detail view only
    assert "STAGE" not in panel
    assert "env_step" not in panel


def test_render_training_panel_detail_view_shows_timing_tree_with_shares() -> None:
    stats = _panel_stats(
        timings=(
            TimingNode(
                "collector",
                20.0,
                (
                    TimingNode(
                        "env_step",
                        18.0,
                        (
                            TimingNode("apply_action", 1.0),
                            TimingNode("physics", 15.0, (TimingNode("read", 12.0),)),
                            TimingNode("reset", 2.0),
                        ),
                    ),
                    TimingNode("sync", 0.5, (TimingNode("weights", 0.25),)),
                ),
            ),
            TimingNode("learner", 3.0, (TimingNode("update", 3.0, (TimingNode("critic", 2.0),)),)),
        ),
        metrics={"timing/queue_depth": 1.0, "diagnostics/UTD": 0.5},
    )

    overview = _render_panel(stats)
    detail = _render_panel(stats, view="timing")

    assert "Scope" not in overview
    assert "Scope" in detail
    assert "collector" in detail
    assert "learner" in detail
    assert "env_step" in detail
    assert "queue_depth" in overview
    assert "queue_depth" not in detail
    assert "diagnostics (1)" in overview
    assert "diagnostics (1)" not in detail
    # env_step sub-stages render as an indented subtree under their total,
    # with second-level stages (physics -> read) nested one level deeper
    assert "apply_action" in detail
    assert "physics" in detail
    assert "read" in detail
    assert "reset" in detail
    # known group totals render a share column
    assert "%" in detail


@pytest.mark.parametrize("rich", [False, True])
def test_metrics_group_by_first_slash_with_literal_relative_labels(rich: bool) -> None:
    metrics = {
        "custom/optimizer/loss": 0.25,
        "custom/return": -0.5,
        "standalone": 2.0,
        "ungrouped/standalone": 3.0,
        "[red]literal/value": 4.0,
        "episode/return": 5.0,
        "runtime/env_steps": 6.0,
        "timing/update_ms": 7.0,
        "sys/cpu_percent": 8.0,
    }
    stats = _panel_stats(metrics=metrics)
    text = _render_panel(stats) if rich else format_training_panel(stats)

    assert "optimizer/loss" in text
    assert "custom/optimizer/loss" not in text
    assert "[red]literal" in text
    assert "standalone" in text
    assert "2.000" in text and "3.000" in text
    assert "-0.500" in text
    assert "+0.250" not in text
    for group, label in (
        ("episode", "return"),
        ("runtime", "env_steps"),
        ("timing", "update_ms"),
        ("sys", "cpu_percent"),
    ):
        assert group in text and label in text
    assert text.index("optimizer/loss") < text.index("-0.500")  # insertion order, not magnitude
    assert stats.metrics == metrics  # rendering never rewrites canonical identities


def test_metric_relative_labels_preserve_full_paths() -> None:
    label = "optimizer/nested/long_metric_label"
    stats = _panel_stats(metrics={f"custom/{label}": 0.125})
    assert label in _render_panel(stats, width=240)
    assert label in format_training_panel(stats)


def test_render_training_panel_shows_saved_checkpoint_path() -> None:
    panel = _render_panel(_panel_stats(checkpoint_path="/runs/cartpole/model_0000002.pt"))

    assert "saved checkpoint" in panel
    assert "/runs/cartpole/model_0000002.pt" in panel


def test_render_training_panel_reports_system_health() -> None:
    stats = _panel_stats(
        gpu_utilization_percent=85.0,
        memory_usage=MemoryUsage(used_bytes=1024**3, total_bytes=2 * 1024**3),
    )

    panel = _render_panel(stats)

    assert "CPU" in panel
    assert "GPU 85%" in panel
    assert "RAM 1.0/2.0 GiB" in panel
    assert "VRAM n/a" in panel


def test_overview_aggregates_gpu_devices_and_system_view_shows_per_gpu() -> None:
    from motrix_rl.system_metrics import GpuDeviceUsage

    stats = _panel_stats(
        gpu_devices=[
            GpuDeviceUsage(
                index=0,
                utilization_percent=85.0,
                memory=MemoryUsage(used_bytes=1024**3, total_bytes=2 * 1024**3),
                name="NVIDIA GeForce RTX 4090",
            ),
            GpuDeviceUsage(index=1, utilization_percent=40.0, memory=None),
        ]
    )

    overview = _render_panel(stats, view="overview")

    # Overview/timing cards stay aggregate-only (mean util, summed VRAM)
    assert "GPU 62%" in overview
    assert "VRAM 1.0/2.0 GiB" in overview
    assert "GPU0" not in overview
    assert "GPU1" not in overview

    from motrix_rl.system_metrics import CpuLoad

    stats = _panel_stats(
        gpu_devices=stats.gpu_devices,
        cpu_load=CpuLoad(
            utilization_percent=62.5,
            used_logical_cpus=125.0,
            logical_cpu_count=200,
            physical_core_count=100,
            iowait_percent=0.0,
            steal_percent=0.0,
            per_core_percent=tuple(100.0 if i % 50 == 0 else 0.0 for i in range(200)),
            model_name="AMD EPYC 9654 96-Core Processor",
        ),
    )

    system = _render_panel(stats, view="system")

    # The CPU card leads with the host's model name
    assert "EPYC 9654" in system

    # The dedicated system view lists every device, with its model name
    assert "GPU0" in system and "85%" in system
    assert "RTX 4090" in system
    assert "GPU1" in system and "40%" in system
    assert "n/a" in system
    assert "1.0/2.0 GiB" in system
    # per-core spectrum: one glyph per logical core, wrapped at 48 per row
    # (48 glyphs + 47 inter-core gaps span the same width as the old 96-glyph row)
    assert system.count("cores 0-47") == 1
    assert system.count("cores 48-95") == 1
    assert system.count("cores 192-199") == 1
    # default style is the partial-height glyph spectrum: idle cores show the
    # lowest glyph, busy ones the full block, and no bitmap rows appear
    assert "▁" in system
    assert "▄" not in system
    # a dim ceiling line marks each column's 100% reference: lower-eighth
    # blocks on the row above, touching full-height columns below
    assert "▔" not in system
    # overview shows none of the per-core detail
    assert "cores" not in _render_panel(stats, view="overview")


def test_render_training_panel_falls_back_to_aggregate_gpu_without_device_stats() -> None:
    stats = _panel_stats(gpu_utilization_percent=85.0)

    panel = _render_panel(stats)

    assert "GPU 85%" in panel
    assert "VRAM n/a" in panel


def test_cpu_spectrum_style_env_override(monkeypatch) -> None:
    from motrix_rl.system_metrics import CpuLoad

    stats = _panel_stats(
        cpu_load=CpuLoad(
            utilization_percent=50.0,
            used_logical_cpus=1.0,
            logical_cpu_count=2,
            physical_core_count=1,
            iowait_percent=0.0,
            steal_percent=0.0,
            per_core_percent=(100.0, 25.0),
        )
    )

    monkeypatch.setenv("MOTRIX_PANEL_CPU_SPECTRUM", "bitmap")
    bitmap = _render_panel(stats, view="system")
    assert "▄" not in bitmap
    assert bitmap.count("cores 0-1") == 1
    # bitmap mode: 4 stacked rows for one chunk
    assert sum(1 for line in bitmap.splitlines() if "█" in line and "cores" not in line) >= 3

    monkeypatch.setenv("MOTRIX_PANEL_CPU_SPECTRUM", "bogus")
    assert "▂" in _render_panel(stats, view="system")  # unknown value falls back to height


def test_format_memory_renders_gib_and_missing_values() -> None:
    assert _format_memory(None) == "n/a"
    assert _format_memory(MemoryUsage(used_bytes=1024**3, total_bytes=4 * 1024**3)) == "1.0/4.0 GiB"


def test_compact_metric_value_fits_the_nine_char_value_cell() -> None:
    assert _compact_metric_value(0.4, precision=4, signed=True) == "+0.4000"
    # precision-4 magnitudes below 1e-4 would render as "-3.6200e-05"
    assert _compact_metric_value(-3.62e-05, precision=4, signed=True) == "-3.62e-05"
    # precision-3 values already fit until signed ("+1.235e-04" is 10 chars)
    assert _compact_metric_value(1.235e-04, precision=3) == "1.235e-04"
    assert _compact_metric_value(4.56e-04, precision=3, signed=True) == "+4.56e-04"
    for value in (-3.62e-05, -0.0123, 0.4, 1.2345, 999999.5, 12_345_678.9, 123456789):
        assert len(_compact_metric_value(value, precision=4, signed=True)) <= 9


def test_render_training_panel_keeps_metric_values_on_their_label_line(monkeypatch) -> None:
    stats = _panel_stats(
        metrics={"reward/torque": -3.62e-05, "reward/action_rate": -0.0123, "train/alpha_loss": 1.235e-04},
    )

    for width in (120, 150, 190):
        monkeypatch.setenv("COLUMNS", str(width))
        lines = _render_panel(stats, width=width).splitlines()
        assert any("torque" in line and "e-05" in line for line in lines), f"wrapped at width {width}"
        assert any("action_rate" in line and "-0.012" in line for line in lines), f"wrapped at width {width}"
        assert any("alpha_loss" in line and "e-04" in line for line in lines), f"wrapped at width {width}"


def test_render_training_panel_only_advertises_keyboard_on_posix_tty(monkeypatch) -> None:
    # 1/2 key handling needs a POSIX TTY; other platforms get a plain Live
    stats = _panel_stats()
    monkeypatch.setattr(console_module, "_POSIX_TTY", True)
    assert "keyboard: 1/2/3 switch tabs" in _render_panel(stats)
    monkeypatch.setattr(console_module, "_POSIX_TTY", False)
    assert "keyboard" not in _render_panel(stats)


@pytest.fixture
def _reload_console_module() -> Iterator[None]:
    """Reload the console module after the test, once monkeypatch undid import blocks.

    Listed before ``monkeypatch`` in the test signature so this teardown runs last.
    """
    yield
    importlib.reload(console_module)


def test_console_module_degrades_without_posix_tty_support(_reload_console_module, monkeypatch) -> None:
    # Windows has no termios/tty; hidden modules raise ImportError on import.
    for name in ("termios", "tty", "select"):
        monkeypatch.setitem(sys.modules, name, None)
    reloaded = importlib.reload(console_module)

    assert reloaded._POSIX_TTY is False
    # rendering and the plain-text fallback stay fully functional
    stats = _panel_stats()
    assert "Run progress" in _render_panel(stats)
    assert "iter" in reloaded.format_training_panel(stats)


def test_resume_eta_uses_invocation_progress_not_absolute_iteration() -> None:
    from motrix_rl.console.panel import _eta_seconds, _iter_rate_text

    resumed = _panel_stats(iteration=1000, initial_iteration=990, total_iterations=1010, elapsed_seconds=10.0)
    assert _eta_seconds(resumed) == 10.0
    assert "1 iter/s" in _iter_rate_text(resumed)
    rolling = _panel_stats(iteration=1000, total_iterations=1010, elapsed_seconds=10.0, iterations_per_second=0.5)
    assert _eta_seconds(rolling) == 20.0  # rolling rate wins over cumulative delta
    fresh_done = _panel_stats(iteration=10, total_iterations=10, elapsed_seconds=5.0)
    assert _eta_seconds(fresh_done) == 0.0
    no_progress = _panel_stats(iteration=1000, initial_iteration=1000, total_iterations=1010, elapsed_seconds=5.0)
    assert _eta_seconds(no_progress) is None


@pytest.mark.parametrize("rich", [False, True])
def test_unavailable_episode_values_render_as_na_not_zero(rich) -> None:
    stats = _panel_stats(mean_return=None, mean_episode_length=None)
    text = format_training_panel(stats) if not rich else _render_panel(stats)
    assert "n/a" in text
    assert "nan" not in text


def test_format_training_panel_hides_buffer_row_without_storage() -> None:
    stats = _panel_stats(buffer_size=None, buffer_capacity=None)
    assert "buffer" not in format_training_panel(stats)
    assert " buffer      3/8" in format_training_panel(_panel_stats(buffer_size=3, buffer_capacity=8))


@pytest.mark.parametrize("existing_frame", [False, True])
def test_plain_text_checkpoint_event_shows_path_and_keeps_latest_notice(monkeypatch, capsys, existing_frame) -> None:
    monkeypatch.setattr(console_module, "open_training_live", lambda: (None, None))
    with TrainingPanelSession.open(title="test", interval_seconds=60.0) as session:
        phase = session.metrics_panel(total_iterations=100)
        if existing_frame:
            phase.record({"train/loss": 1.0})
            phase.flush()
        capsys.readouterr()
        phase.event("checkpoint_saved", iteration=1, data={"path": "/tmp/first.pt"})
        assert "saved checkpoint" in capsys.readouterr().out
        phase.event("checkpoint_saved", iteration=2, data={"path": "/tmp/final.pt"})
        assert "/tmp/final.pt" in capsys.readouterr().out
        phase.flush(force=True)
        text = capsys.readouterr().out
        assert "/tmp/final.pt" in text and "/tmp/first.pt" not in text


def test_due_gates_refresh_until_first_submitted_frame(monkeypatch) -> None:
    monkeypatch.setattr(console_module, "open_training_live", lambda: (None, None))
    monkeypatch.setattr(console_module, "emit_training_panel", lambda live, stats, **k: None)
    session = TrainingPanelSession.open(title="test", interval_seconds=60.0)
    phase = session.metrics_panel(total_iterations=100)
    assert phase.due()
    stats = _panel_stats()
    phase._emit(stats)
    assert not phase.due()  # submit refreshed immediately on first frame
    session.close()
    assert session._closed


@pytest.mark.parametrize("duration", [None, 0.0])
def test_timing_share_requires_positive_root_duration(duration: float | None) -> None:
    stats = _panel_stats(timings=(TimingNode("collector", duration, (TimingNode("collect", 5.0),)),))
    assert "Share" in _render_panel(stats, view="timing")
    assert all("%" not in line for line in format_training_panel(stats).splitlines() if "collect 5.000" in line)


@pytest.mark.parametrize("rich", [False, True])
def test_timing_shares_use_root_not_parent_sibling_sum_or_other_roots(rich: bool) -> None:
    stats = _panel_stats(
        timings=(
            TimingNode(
                "collector",
                20.0,
                (
                    TimingNode("env_step", 10.0, (TimingNode("physics", 8.0),)),
                    TimingNode("organization", None, (TimingNode("unscoped", 7.0),)),
                ),
            ),
            TimingNode("learner", 100.0, (TimingNode("optimize", 25.0),)),
        )
    )
    rendered = _render_panel(stats, view="timing") if rich else format_training_panel(stats)
    for name, share in (("env_step", "50%"), ("physics", "40%"), ("unscoped", "35%"), ("optimize", "25%")):
        assert any(name in line and share in line for line in rendered.splitlines())
    assert all("%" not in line for line in rendered.splitlines() if "organization" in line)


def test_boot_plain_output_reports_changes_without_log_frames(monkeypatch, capsys) -> None:
    monkeypatch.setattr(console_module, "open_training_live", lambda: (None, None))
    session = console_module.TrainingPanelSession.open()
    boot = session.boot_panel((BootWorker("collector"),))
    boot.message("waiting")
    boot.refresh()  # plain mode has no frame to redraw; events carry the output
    boot.mark_ready("collector")
    boot.message("building learner")
    session.close()
    assert capsys.readouterr().out.splitlines() == [
        "waiting",
        "collector: ready",
        "building learner",
    ]


def test_boot_and_training_share_live_and_close_once(monkeypatch) -> None:
    updates = []
    stopped = []

    class RecordingLive:
        def update(self, frame, *, refresh: bool) -> None:
            updates.append(frame)

        def stop(self) -> None:
            stopped.append(True)

    live = RecordingLive()
    console = Console(width=100, height=24)
    monkeypatch.setattr(console_module, "open_training_live", lambda **kwargs: (console, live))
    monkeypatch.setattr(
        console_module, "emit_training_panel", lambda target, stats, **kwargs: target.update(stats, refresh=True)
    )
    session = console_module.TrainingPanelSession.open(screen=True, interval_seconds=60.0)
    boot = session.boot_panel((BootWorker("collector"),))
    boot.message("waiting")
    boot.refresh()
    boot.refresh()  # throttled: no event within the interval
    assert len(updates) == 1
    boot.mark_ready("collector")
    assert len(updates) == 2  # readiness events redraw immediately
    phase = session.metrics_panel(total_iterations=100)
    stats = _panel_stats()
    phase._emit(stats)
    assert updates[-1] is stats
    session.close()
    session.close()
    assert updates[-1].iteration == phase.iteration  # closing flushes active metrics, then stops
    assert stopped == [True]


def test_replaced_boot_handles_do_not_update_or_print(monkeypatch, capsys) -> None:
    monkeypatch.setattr(console_module, "open_training_live", lambda: (None, None))
    session = TrainingPanelSession.open()
    old = session.boot_panel((BootWorker("old"),))
    current = session.boot_panel((BootWorker("new"),))
    old.message("retired")
    old.mark_ready("old")
    old.start()
    old.refresh()
    assert old._ready == set()
    assert not old._started
    current.message("active")
    phase = session.metrics_panel(total_iterations=10)
    current.message("retired after metrics")
    current.mark_ready("new")
    phase.record({"train/loss": 1.0})
    # A boot phase after training must not reconstruct a final training frame.
    final = session.boot_panel((BootWorker("final"),))
    final.message("last boot")
    session.close()
    final.message("closed")
    assert capsys.readouterr().out.splitlines() == ["active", "last boot"]


def test_boot_exception_stops_same_live(monkeypatch) -> None:
    stopped = []

    class RecordingLive:
        def update(self, frame, *, refresh: bool) -> None:
            pass

        def stop(self) -> None:
            stopped.append(True)

    monkeypatch.setattr(console_module, "open_training_live", lambda **kwargs: (Console(), RecordingLive()))
    with pytest.raises(RuntimeError, match="startup failed"):
        with console_module.TrainingPanelSession.open(screen=True) as session:
            session.boot_panel((BootWorker("collector"),)).message("waiting")
            raise RuntimeError("startup failed")
    assert stopped == [True]


@pytest.mark.parametrize("rich", [False, True])
def test_overview_hides_exact_projected_keys_not_groups(rich: bool) -> None:
    metrics = {
        "throughput/env_steps_per_s": 100.0,
        "throughput/iterations_per_s": 2.0,
        "throughput/extra": 3.0,
        "custom/projected": 4.0,
        "custom/projected/nested": 5.0,
    }
    stats = _panel_stats(
        metrics=metrics,
        overview_hidden_metrics=frozenset(
            ("throughput/env_steps_per_s", "throughput/iterations_per_s", "custom/projected")
        ),
    )
    text = _render_panel(stats) if rich else format_training_panel(stats)
    assert "env_steps_per_s" not in text
    assert "iterations_per_s" not in text
    assert "extra" in text
    assert "projected/nested" in text
    assert "throughput" in text
    assert "custom" in text
    assert stats.metrics == metrics


@pytest.mark.parametrize("view", ["overview", "timing", "system"])
@pytest.mark.parametrize("show_throughput", [False, True])
@pytest.mark.parametrize("show_episode_summary", [False, True])
def test_optional_summary_cards_leave_only_filled_columns(
    view: str, show_throughput: bool, show_episode_summary: bool
) -> None:
    stats = _panel_stats(show_throughput=show_throughput, show_episode_summary=show_episode_summary)
    frame = render_training_panel(stats, view=view)
    summary = frame.renderable.renderables[0]
    assert len(summary.columns) == 3 + show_throughput + show_episode_summary
    assert all(len(column._cells) == 1 for column in summary.columns)
    text = _render_panel(stats, view=view)
    assert ("Throughput" in text) is show_throughput
    assert ("Episode stats" in text) is show_episode_summary
    for label in ("Run progress", "Timing", "System health"):
        assert label in text
    plain = format_training_panel(stats)
    assert ("env-steps/s" in plain) is show_throughput
    assert ("rollout" in plain) is show_episode_summary
