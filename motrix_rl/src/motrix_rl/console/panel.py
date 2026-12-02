# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Console display helpers shared by RL training backends."""

from __future__ import annotations

import math
import os
import re
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from motrix_rl.console.metric_panel import MetricsPanel

from motrix_rl.console.boot import BootPanel, BootWorker
from motrix_rl.system_metrics import CpuLoad, GpuDeviceUsage, MemoryUsage

try:  # cbreak keyboard input needs a POSIX terminal; other platforms keep a plain Live
    import select
    import termios
    import tty

    _POSIX_TTY = True
except ImportError:
    _POSIX_TTY = False

try:  # optional pretty console; callers fall back to plain text if unavailable
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table

    _RICH = True
except ImportError:  # pragma: no cover
    _RICH = False


@dataclass(frozen=True, slots=True)
class TimingNode:
    """One timing scope; children divide by this scope's explicit duration.

    Durations are milliseconds from the same sampling window. None denotes an
    organizational node, not an aggregate inferred from its children.
    """

    name: str
    duration_ms: float | None
    children: tuple[TimingNode, ...] = ()


@dataclass(frozen=True)
class ThroughputSummary:
    """Canonical metric keys projected into the optional throughput summary."""

    env_steps_key: str = "throughput/env_steps_per_s"
    iterations_key: str = "throughput/iterations_per_s"


@dataclass(frozen=True)
class EpisodeSummary:
    """Canonical metric keys projected into the optional episode summary."""

    return_key: str = "episode/recent_return_mean"
    length_key: str = "episode/recent_length_mean"


@dataclass(frozen=True)
class TimingView:
    """Route one metric namespace to the timing tab without changing stored keys."""

    prefix: str = "timing/"
    overview: bool = False

    def __post_init__(self) -> None:
        if not self.prefix or not self.prefix.endswith("/"):
            raise ValueError("TimingView.prefix must be nonempty and end with '/' ")


@dataclass(frozen=True)
class TrainingPanelStats:
    """Structured stats consumed by the shared RL training panel.

    Fields required by the panel layout are explicit dataclass attributes.
    Canonical metric keys retain their identity until the rendering boundary.
    """

    iteration: int
    total_iterations: int
    steps_per_second: float | None
    elapsed_seconds: float
    mean_return: float | None
    mean_episode_length: float | None
    collect_ms: float
    learn_ms: float
    learn_percent: float
    warming: bool = False
    # Replay/rollout storage occupancy in transitions; None hides the
    # plain-text buffer row for backends without meaningful storage counts.
    buffer_size: float | None = None
    buffer_capacity: float | None = None
    # Rolling-window iteration rate; None = same unavailable-rate semantics as
    # steps_per_second. Falls back to the cumulative average when absent.
    iterations_per_second: float | None = None
    # Iteration already reached before this invocation (resume baseline); rate
    # and ETA averages must count only progress made during this invocation.
    initial_iteration: int = 0
    metrics: Mapping[str, float] = field(default_factory=dict)
    # Summary projection changes overview presentation, never canonical metrics.
    overview_hidden_metrics: frozenset[str] = frozenset()
    show_throughput: bool = True
    show_episode_summary: bool = True
    # Independent roots represent concurrent timing scopes, never a serial sum.
    timings: tuple[TimingNode, ...] = ()
    timing_extras: Mapping[str, float] = field(default_factory=dict)
    cpu_load: CpuLoad | None = None
    gpu_utilization_percent: float | None = None
    memory_usage: MemoryUsage | None = None
    gpu_memory_usage: MemoryUsage | None = None
    # Per-device GPU utilization/memory; when present the system card renders
    # one line per accelerator instead of the aggregate GPU/VRAM fields.
    gpu_devices: Sequence[GpuDeviceUsage] | None = None
    checkpoint_path: str | None = None


class _InputLive(Live):
    """Rich Live display with direct single-key input from the controlling TTY."""

    def start(self):
        # One try/except spans the whole setup: a termios failure mid-way must
        # still restore the saved TTY state and close an opened /dev/tty FD.
        self._stdin_state = None
        self._input_fd = None
        self._owns_input_fd = False
        try:
            if sys.stdin.isatty():
                self._input_fd = sys.stdin.fileno()
            else:
                try:
                    self._input_fd = os.open("/dev/tty", os.O_RDONLY | os.O_NONBLOCK)
                    self._owns_input_fd = True
                except OSError:
                    self._input_fd = None
            if self._input_fd is not None:
                fd = self._input_fd
                self._stdin_state = (fd, termios.tcgetattr(fd))
                tty.setcbreak(fd)
                attrs = termios.tcgetattr(fd)
                attrs[3] &= ~termios.ECHO
                termios.tcsetattr(fd, termios.TCSANOW, attrs)
            return super().start()
        except BaseException:
            self._restore_stdin()
            raise

    def stop(self):
        try:
            return super().stop()
        finally:
            self._restore_stdin()

    def _restore_stdin(self):
        state = self._stdin_state
        if state is not None:
            fd, attrs = state
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            self._stdin_state = None
        if self._owns_input_fd and self._input_fd is not None:
            os.close(self._input_fd)
        self._input_fd = None
        self._owns_input_fd = False


def open_training_live(*, screen: bool = False):
    """Start a rich live panel on TTYs, otherwise return ``(None, None)``."""
    if not _RICH or not sys.stdout.isatty():
        return None, None
    console = Console()
    live = (_InputLive if _POSIX_TTY else Live)(
        console=console, auto_refresh=False, vertical_overflow="visible", screen=screen
    )
    live.start()
    return console, live


class BootPanelView:
    """Phase handle that records startup facts and draws through the session.

    Inputs split by kind: ``boot_panel(workers)`` binds the spawn-fixed
    structure (identities, log paths) once; ``mark_ready`` and ``start``
    advance monotonic state; ``message`` overwrites the single phase line;
    ``refresh`` redraws at the session cadence so log tails keep scrolling.
    Creating another phase retires this handle; closing the session also makes
    further events no-ops.
    """

    def __init__(self, session: TrainingPanelSession, workers: Sequence[BootWorker]) -> None:
        self._session = session
        self._workers = tuple(workers)
        self._ready: set[str] = set()
        self._started = False
        self._message = ""
        self._last_refresh = 0.0

    def mark_ready(self, *names: str) -> None:
        """State: these workers finished booting; the event redraws once."""
        session = self._session
        if not session._is_active(self) or not names:
            return
        self._ready.update(names)
        if session.live is not None:
            self._redraw()
        else:
            print(" | ".join(f"{name}: ready" for name in names))

    def start(self) -> None:
        """State: the barrier released; every worker row shows ``starting``."""
        session = self._session
        if not session._is_active(self):
            return
        self._started = True
        if session.live is not None:
            self._redraw()

    def message(self, text: str) -> None:
        """Message: overwrite the phase line; changes redraw immediately."""
        session = self._session
        if not session._is_active(self) or text == self._message:
            return
        self._message = text
        if session.live is not None:
            self._redraw()
        else:
            print(text)

    def refresh(self) -> None:
        """Cadence: redraw at the session interval so log tails advance."""
        session = self._session
        if not session._is_active(self):
            return
        now = time.monotonic()
        if now - self._last_refresh < session.interval_seconds:
            return
        if session.live is not None:
            self._redraw()

    def _redraw(self) -> None:
        session = self._session
        self._last_refresh = time.monotonic()
        frame = BootPanel(session.title, session.console).render(
            self._workers, ready=self._ready, started=self._started, message=self._message
        )
        session.live.update(frame, refresh=True)


class TrainingPanelSession:
    """Own terminal resources and the identity of the current display phase."""

    def __init__(self, *, title: str = "rl", interval_seconds: float = 1.0) -> None:
        self.title = title
        self.interval_seconds = interval_seconds
        self.console = None
        self.live = None
        self._closed = False
        self._active: BootPanelView | MetricsPanel | None = None

    @classmethod
    def open(cls, *, title: str = "rl", interval_seconds: float = 1.0, screen: bool = False) -> TrainingPanelSession:
        session = cls(title=title, interval_seconds=interval_seconds)
        session.console, session.live = open_training_live(screen=True) if screen else open_training_live()
        return session

    def __enter__(self) -> TrainingPanelSession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _is_active(self, phase: BootPanelView | MetricsPanel) -> bool:
        return not self._closed and self._active is phase

    def _activate(self, phase: BootPanelView | MetricsPanel) -> None:
        self._active = phase

    def boot_panel(self, workers: Sequence[BootWorker]) -> BootPanelView:
        """Replace the current phase with a startup display handle."""
        phase = BootPanelView(self, workers)
        self._activate(phase)
        return phase

    def metrics_panel(
        self,
        *,
        total_iterations: int,
        initial_iteration: int = 0,
        initial_env_steps: int = 0,
        reductions: Mapping[str, Literal["mean", "last"]] | None = None,
        default_reduction: Literal["mean", "last"] = "last",
        throughput_summary: ThroughputSummary | None = ThroughputSummary(),
        episode_summary: EpisodeSummary | None = EpisodeSummary(),
        timing_view: TimingView = TimingView(),
    ) -> MetricsPanel:
        """Replace the current phase with an independent metrics consumer."""
        from motrix_rl.console.metric_panel import MetricsPanel

        phase = MetricsPanel(
            self,
            total_iterations=total_iterations,
            initial_iteration=initial_iteration,
            initial_env_steps=initial_env_steps,
            reductions=reductions,
            default_reduction=default_reduction,
            throughput_summary=throughput_summary,
            episode_summary=episode_summary,
            timing_view=timing_view,
        )
        self._activate(phase)
        return phase

    def _draw(self, stats: TrainingPanelStats) -> None:
        emit_training_panel(self.live, stats, title=self.title)

    def close(self) -> None:
        if self._closed:
            return
        from motrix_rl.console.metric_panel import MetricsPanel

        try:
            if isinstance(self._active, MetricsPanel):
                self._active.flush(force=True)
        finally:
            self._closed = True
            if self.live is not None:
                self.live.stop()
                self.live = None


def emit_training_panel(live, stats: TrainingPanelStats, *, title: str = "rl") -> None:
    """Render one training panel; 1/2/3 switch overview, timing and system views."""
    if live is not None:
        view = getattr(live, "_motrix_view", "overview")
        input_fd = getattr(live, "_input_fd", None)
        if input_fd is not None:
            ready, _, _ = select.select([input_fd], [], [], 0)
            if ready:
                try:
                    command = os.read(input_fd, 1).decode("utf-8", errors="ignore").lower()
                except OSError:
                    command = ""
                if command in ("1", "2", "3"):
                    view = {"1": "overview", "2": "timing", "3": "system"}[command]
        live._motrix_view = view
        panel = render_training_panel(stats, title=title, view=view)
        live.update(panel, refresh=True)
    else:
        print(format_training_panel(stats, title=title))


def _available(value: float | None) -> bool:
    """A metric is renderable only when it is a finite observation."""
    return value is not None and math.isfinite(value)


def _format_value(value: Any, precision: int = 3, signed: bool = False) -> str:
    if isinstance(value, float):
        sign = "+" if signed else ""
        magnitude = abs(value)
        use_scientific = math.isfinite(value) and value != 0.0 and (magnitude < 10**-precision or magnitude >= 1e6)
        notation = "e" if use_scientific else "f"
        return f"{value:{sign}.{precision}{notation}}"
    if isinstance(value, int):
        return f"{value:+d}" if signed else str(value)
    return str(value)


def _group_metrics(
    metrics: Mapping[str, float], *, hidden: frozenset[str] = frozenset()
) -> dict[str, list[tuple[str, float]]]:
    """Derive display groups without changing the canonical metric mapping."""
    groups: dict[str, list[tuple[str, float]]] = {}
    for key, value in metrics.items():
        if key in hidden:
            continue
        group, separator, label = key.partition("/")
        if not separator:
            group, label = "ungrouped", key
        groups.setdefault(group, []).append((label, value))
    return groups


def _format_metric_items(items: Sequence[tuple[str, float]]) -> list[str]:
    return [f"{key} {_format_value(value)}" for key, value in items]


def _format_duration(seconds: float) -> str:
    """Compact elapsed/remaining time: ``3h05m``, ``12m07s`` or ``0m45s``."""
    t = max(0, int(seconds))
    h, m, sec = t // 3600, (t % 3600) // 60, t % 60
    return f"{h}h{m:02d}m" if h else f"{m}m{sec:02d}s"


def _eta_seconds(stats: TrainingPanelStats) -> float | None:
    """Remaining-time estimate from this invocation's iteration rate.

    The rolling ``iterations_per_second`` is preferred because backends that
    provide it already exclude pre-resume progress. Otherwise the cumulative
    average anchors to ``initial_iteration`` so a resumed run does not divide
    previously accumulated iterations by this invocation's elapsed time; a
    completed run has no remaining time.
    """
    if stats.iteration >= stats.total_iterations:
        return 0.0
    if stats.iterations_per_second is not None:
        rate = stats.iterations_per_second
    else:
        done = stats.iteration - stats.initial_iteration
        if done <= 0 or stats.elapsed_seconds <= 0.0:
            return None
        rate = done / stats.elapsed_seconds
    if rate <= 0.0:
        return None
    return (stats.total_iterations - stats.iteration) / rate


def _iter_rate_text(stats: TrainingPanelStats) -> str:
    if stats.iterations_per_second is not None:
        return f"{stats.iterations_per_second:,.0f} iter/s"
    done = stats.iteration - stats.initial_iteration
    if stats.steps_per_second is None or done <= 0:
        return "warming up" if stats.warming else "measuring…"
    return f"{done / max(stats.elapsed_seconds, 1e-9):,.0f} iter/s"


def format_training_panel(stats: TrainingPanelStats, *, title: str = "rl") -> str:
    """Render a plain-text RL training panel from backend-provided scalar stats."""

    hms = _format_duration

    def si(n: float) -> str:
        for unit in ("", "k", "M"):
            if abs(n) < 1000:
                return f"{n:.0f}{unit}" if unit == "" else f"{n:.1f}{unit}"
            n /= 1000.0
        return f"{n:.1f}G"

    width = 84
    pct = 100.0 * stats.iteration / max(stats.total_iterations, 1)
    eta = _eta_seconds(stats)
    eta_text = f" - eta ~{hms(eta)}" if eta is not None else ""
    sps_text = (
        f"{stats.steps_per_second:.0f} env-steps/s"
        if stats.steps_per_second is not None
        else ("warming up" if stats.warming else "measuring…")
    )
    throughput_text = f"{sps_text} - " if stats.show_throughput else ""
    header = (
        f" {title} - iter {stats.iteration}/{stats.total_iterations} ({pct:.1f}%) - "
        f"{throughput_text}{hms(stats.elapsed_seconds)}{eta_text}"
    )
    return_text = f"{stats.mean_return:>9.3f}" if _available(stats.mean_return) else "     n/a"
    length_text = f"{stats.mean_episode_length:>7.1f}" if _available(stats.mean_episode_length) else "    n/a"
    lines = [
        "-" * width,
        header,
        "-" * width,
    ]
    if stats.show_episode_summary:
        lines.append(f" rollout     return {return_text}   ep_len {length_text}")
    if stats.cpu_load is not None:
        load = stats.cpu_load
        cores = f", {load.physical_core_count}C" if load.physical_core_count is not None else ""
        lines.append(
            f" system      cpu {load.utilization_percent:>5.1f}% "
            f"({load.used_logical_cpus:.1f}/{load.logical_cpu_count}T{cores})   "
            f"iowait {load.iowait_percent:.1f}%   steal {load.steal_percent:.1f}%"
        )
    # Plain-text fallback mirrors the overview card: aggregate GPU stats only
    # (per-device detail is the interactive System view's job).
    devices = stats.gpu_devices or ()
    if devices:
        gpu_util, gpu_mem = _aggregate_gpu_devices(devices)
    else:
        gpu_util, gpu_mem = stats.gpu_utilization_percent, stats.gpu_memory_usage
    if gpu_util is not None or gpu_mem is not None:
        parts = [f"{gpu_util:.0f}%" if gpu_util is not None else "n/a", _format_memory(gpu_mem)]
        lines.append(" system      gpu " + "  ".join(parts))
    for name, values in _group_metrics(stats.metrics, hidden=stats.overview_hidden_metrics).items():
        toks = _format_metric_items(values)
        prefix = f" {name} "
        colw = max(len(token) for token in toks) + 2
        per_line = max(1, (width - len(prefix)) // colw)
        for i in range(0, len(toks), per_line):
            row = "".join(token.ljust(colw) for token in toks[i : i + per_line])
            lines.append(((prefix if i == 0 else " " * len(prefix)) + row).rstrip())
    if stats.buffer_capacity:
        buf = f"{si(stats.buffer_size)}/{si(stats.buffer_capacity)}"
        lines.append(f" buffer      {buf}")

    # The standalone collect/learn row is for panels without timing groups;
    # tree panels fold those values into their group titles instead.
    if not stats.timings:
        lines.append(f" timing      collect {stats.collect_ms:.1f}ms   learn {stats.learn_ms:.1f}ms")
    for root in stats.timings:
        _append_timing_node_lines(lines, root)
    for name, values in _group_metrics(stats.timing_extras).items():
        lines.append(f" {name}(detail) " + "   ".join(_format_metric_items(values)))
    if stats.checkpoint_path:
        lines.append(f" saved checkpoint  {stats.checkpoint_path}")
    lines.append("-" * width)
    return "\n".join(lines)


def _strip_markup(text: str) -> str:
    """Drop rich-style ``[tag]`` markup so plain-text output stays clean."""
    return re.sub(r"\[[^\]]*\]", "", text)


def _timing_share(node: TimingNode, parent: TimingNode) -> str | None:
    if node.duration_ms is None or parent.duration_ms is None or parent.duration_ms <= 0.0:
        return None
    return f"{100.0 * node.duration_ms / parent.duration_ms:.0f}%"


def _append_timing_node_lines(lines: list[str], root: TimingNode) -> None:
    """Render the same timing forest as Rich, with direct-parent shares."""

    def label(node: TimingNode) -> str:
        name = node.name
        return f"{name} {_format_value(node.duration_ms)} ms" if node.duration_ms is not None else name

    lines.append(" " + label(root))

    def append(parent: TimingNode, prefix: str) -> None:
        for index, child in enumerate(parent.children):
            last = index == len(parent.children) - 1
            share = _timing_share(child, parent)
            lines.append(prefix + ("└─ " if last else "├─ ") + label(child) + (f"   {share}" if share else ""))
            append(child, prefix + ("   " if last else "│  "))

    append(root, "   ")


def _timing_totals(stats: TrainingPanelStats) -> tuple[float, float]:
    """Return the canonical parent totals stored on TrainingPanelStats."""
    return stats.collect_ms, stats.learn_ms


# ---------------------------------------------------------------------------
# Prototype layout renderer
#
# Keep the plain-text helpers above for callers that imported them during the
# initial console experiment.  The definitions below are the public renderer
# used by ``emit_training_panel`` and deliberately mirror the compact/timing
# prototypes in docs/prototypes.
def _prototype_metric_cell(
    key: str,
    value: Any,
    *,
    precision: int = 3,
    signed: bool = False,
    label_width: int = 22,
):
    from rich.text import Text

    name = key
    text = Text(f"{name:<{label_width}} ", style="white")
    color = "white"
    if signed and isinstance(value, (float, int)):
        color = "green" if value >= 0 else "red"
    text.append(f"{_compact_metric_value(value, precision=precision, signed=signed):>9}", style=color)
    return text


def _compact_metric_value(value: Any, *, precision: int = 3, signed: bool = False) -> str:
    """Fit a metric value into the fixed 9-char cell so metric rows never wrap.

    Values that outgrow the cell (e.g. ``-3.6200e-05`` at precision 4) fall
    back to two-digit scientific notation, keeping the grid geometry stable
    whatever magnitudes are currently on screen.
    """
    formatted = _format_value(value, precision=precision, signed=signed)
    if len(formatted) <= 9 or not isinstance(value, (int, float)) or not math.isfinite(value):
        return formatted
    return f"{value:+.2e}" if signed else f"{value:.2e}"


def _rich_compact_metric_grid(items: Sequence[tuple[str, float]], *, limit: int | None):
    grid = Table.grid(expand=True, padding=(0, 1))
    # A metric cell is roughly 25–30 terminal columns wide. Adapt the number
    # of columns to the real TTY instead of forcing every group into two.
    terminal_width = shutil.get_terminal_size((120, 24)).columns
    column_count = max(2, min(4, terminal_width // 30))
    for index in range(column_count):
        grid.add_column(ratio=1)
        if index < column_count - 1:
            grid.add_column(width=1, justify="center")
    pairs = list(items)
    visible = pairs if limit is None else pairs[:limit]
    # Compact grids render one Panel deep, so
    # budget for that panel's border and padding. Each metric cell needs label
    # + separator + 9-char value; deriving the label width from the exact rich
    # column arithmetic keeps every cell on one line down to narrow widths.
    column_width = (terminal_width - 8 - 3 * column_count) // column_count
    label_width = max(12, min(32, column_width - 11))
    cells = [_prototype_metric_cell(k, v, label_width=label_width) for k, v in visible]
    omitted = 0 if limit is None else len(pairs) - len(visible)
    if omitted:
        from rich.text import Text

        cells.append(Text(f"+{omitted} more", style="cyan"))
    for index in range(0, len(cells), column_count):
        row: list[Any] = []
        for column, cell in enumerate(cells[index : index + column_count]):
            if column:
                from rich.text import Text

                row.append(Text("│", style="grey50"))
            row.append(cell)
        grid.add_row(*row)
    return grid


def _rich_timing_grid(root: TimingNode) -> Table:
    from rich.text import Text

    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(ratio=1)
    grid.add_column(justify="right", width=11)

    def has_shares(node: TimingNode) -> bool:
        return any(_timing_share(child, node) is not None or has_shares(child) for child in node.children)

    show_shares = has_shares(root)
    if show_shares:
        grid.add_column(justify="right", width=8)
    header = [Text("STAGE", style="dim"), Text("MEAN", style="dim")]
    if show_shares:
        header.append(Text("SHARE", style="dim"))
    grid.add_row(*header)

    def append(parent: TimingNode, prefix: str = "") -> None:
        for index, child in enumerate(parent.children):
            last = index == len(parent.children) - 1
            branch = "└─ " if last else "├─ "
            cells = [
                Text(prefix + branch + child.name, style="white"),
                f"{_format_value(child.duration_ms)} ms" if child.duration_ms is not None else "",
            ]
            if show_shares:
                cells.append(_timing_share(child, parent) or "")
            grid.add_row(*cells)
            append(child, prefix + ("   " if last else "│  "))

    append(root)
    return grid


def _prototype_bar(fraction: float, *, width: int = 22, style: str = "cyan"):
    from rich.text import Text

    filled = max(0, min(width, round(width * fraction)))
    result = Text("━" * filled, style=style)
    result.append("━" * (width - filled), style="grey23")
    return result


def _cpu_spectrum_rows(
    per_core: Sequence[float], load_style, core_ids: Sequence[int] | None = None, per_row: int = 48
) -> list:
    """Per-core CPU utilization spectrum rows for the System view.

    Style is selected by ``MOTRIX_PANEL_CPU_SPECTRUM`` (height | shade |
    bitmap; default height). The code cannot probe the terminal font, so the
    override exists for fonts that render partial-height or shade block
    glyphs as indistinguishable equal blocks:

    * ``height`` — one ``▁▂▃▄▅▆▇█`` glyph per core (prettiest; needs a font
      with correct block-element metrics, e.g. Cascadia Mono, Sarasa Term,
      any Nerd Font);
    * ``shade`` — density glyphs ``░▒▓█``, same height by design;
    * ``bitmap`` — btop-style columns of ``█``/spaces on 4 rows, only two
      distinct characters so it survives every font.

    One space separates adjacent cores so same-height neighbours don't fuse
    into a solid bar; the default row of 48 cores + 47 gaps spans the same
    ~95 columns as the previous unspaced 96-core row.
    """
    from rich.text import Text

    style = os.environ.get("MOTRIX_PANEL_CPU_SPECTRUM", "height").lower()
    if style not in ("height", "shade", "bitmap"):
        style = "height"
    rows: list = []
    label_width = 14  # "cores 192-199  "
    for start in range(0, len(per_core), per_row):
        chunk = per_core[start : start + per_row]
        if core_ids is not None:
            ids = core_ids[start : start + per_row]
            label = f"cores {ids[0]}-{ids[-1]}".ljust(label_width)
        else:
            label = f"cores {start}-{start + len(chunk) - 1}".ljust(label_width)
        if style in ("height", "shade"):
            # Leading space: idle cores render blank so the dim ▁ ceiling caps
            # are the ONLY ▁ on screen (otherwise an idle column would look
            # like it touches the 100% reference).
            levels = " ▁▂▃▄▅▆▇█" if style == "height" else "░▒▓█"
            spectrum = Text()
            for i, value in enumerate(chunk):
                if i:
                    spectrum.append(" ")
                glyph = levels[min(int(value / 100.0 * (len(levels) - 1)), len(levels) - 1)]
                spectrum.append(glyph, style=load_style(value))
            if style == "height":
                # Ceiling line above the skyline: marks each column's 100%
                # reference. The lower-one-eighth block is used because it sits
                # at the BOTTOM of its own cell — a full-height column below
                # touches it, forming one connected bar (▔ would leave a 7/8-row
                # gap between the cap and the skyline).
                rows.append(Text.assemble((" " * label_width, "dim"), (" ".join("▁" for _ in chunk), "dim")))
            rows.append(Text.assemble((label, "dim"), (spectrum,)))
        else:
            height = 4
            for level in range(height, 0, -1):  # top row first
                threshold = 100.0 * (level - 1) / height
                row = Text()
                for i, value in enumerate(chunk):
                    if i:
                        row.append(" ")
                    row.append(
                        "█" if value > threshold else " ", style=load_style(value) if value > threshold else "dim"
                    )
                rows.append(Text.assemble((label if level == height else " " * label_width, "dim"), (row,)))
    return rows


def _prototype_system_page(stats: TrainingPanelStats, load_style, memory_style):
    """Dedicated per-device system view: host summary + one row per GPU.

    The overview/timing cards stay aggregate-only, so 8-GPU hosts get their
    per-device detail here instead of an overflowing System health card. CPU
    load is shown as a compact per-core spectrum (one block glyph per logical
    core, height and color by utilization) — readable at 192 cores without a
    per-core table.
    """
    from rich.table import Table
    from rich.text import Text

    load = stats.cpu_load
    cpu_parts: list[Any] = []
    if load is not None and load.model_name:
        cpu_parts.append(Text(load.model_name, style="dim"))
    if load is not None and load.per_core_percent:
        cpu_parts.extend(_cpu_spectrum_rows(load.per_core_percent, load_style, load.per_core_ids))
    else:
        # RAM is not repeated here — the always-visible System health card in
        # the summary row already carries it.
        cpu_parts.append(Text("no per-core samples", style="dim"))

    devices = stats.gpu_devices or ()
    columns = Table(header_style="dim", expand=True, show_edge=False, box=None)
    columns.add_column("Device", no_wrap=True)
    columns.add_column("Utilization", justify="right", no_wrap=True)
    columns.add_column("VRAM", justify="right", no_wrap=True)
    columns.add_column("VRAM load", ratio=1)
    if not devices:
        columns.add_row(
            Text("no per-device GPU samples", style="dim"),
            Text(
                f"{stats.gpu_utilization_percent:.0f}%" if stats.gpu_utilization_percent is not None else "n/a",
                style=load_style(stats.gpu_utilization_percent),
            ),
            Text(_format_memory(stats.gpu_memory_usage), style=memory_style(stats.gpu_memory_usage)),
            "",
        )
    for device in devices:
        util = device.utilization_percent
        bar = ""
        if device.memory is not None and device.memory.total_bytes > 0:
            width = 16
            filled = round(width * device.memory.used_bytes / device.memory.total_bytes)
            bar = "█" * filled + "░" * (width - filled)
        device_cell = Text(f"GPU{device.index}", style="white")
        if device.name:
            device_cell.append(f"  {device.name}", style="dim")
        columns.add_row(
            device_cell,
            Text(f"{util:.0f}%" if util is not None else "n/a", style=load_style(util)),
            Text(_format_memory(device.memory), style=memory_style(device.memory)),
            Text(bar, style=memory_style(device.memory)),
        )

    # CPU and GPU are separate blocks: the aggregate CPU summary sits in the
    # CPU card's title (top-right corner), RAM heads the body next to the
    # per-core spectrum, and the device table fills the GPU card.
    if load is not None:
        summary = (
            f"CPU {load.utilization_percent:.0f}% "
            f"({load.used_logical_cpus:.1f}/{load.logical_cpu_count}T"
            + (f", {load.physical_core_count}C" if load.physical_core_count is not None else "")
            + ")"
        )
        cpu_title = Text(summary, justify="right", style=f"bold {load_style(load.utilization_percent)}")
    else:
        cpu_title = Text("CPU n/a", justify="right", style="dim")
    cpu_card = Panel(
        Group(*cpu_parts),
        title=cpu_title,
        border_style="grey37",
        padding=(0, 1),
    )
    gpu_card = Panel(
        columns,
        title=f"GPU ({len(devices)} devices)" if devices else "GPU",
        border_style="grey37",
        padding=(0, 1),
    )
    return Group(cpu_card, gpu_card)


def _prototype_tabs(stats: TrainingPanelStats, view: str):
    from rich.text import Text

    tabs = Table.grid(expand=True, padding=(0, 2))
    tabs.add_column()
    tabs.add_column()
    tabs.add_column()
    tabs.add_column(ratio=1, justify="right")
    labels = ("Overview", "Timing", "System")
    row = [Text(label, style="bold cyan" if label.lower() == view else "dim") for label in labels]
    if _POSIX_TTY:  # key handling is POSIX-only; don't advertise it elsewhere
        row.append(Text("keyboard: 1/2/3 switch tabs", style="dim"))
    tabs.add_row(*row)
    return tabs


def _format_memory(memory: MemoryUsage | None) -> str:
    if memory is None:
        return "n/a"
    gib = 1024**3
    return f"{memory.used_bytes / gib:.1f}/{memory.total_bytes / gib:.1f} GiB"


def _aggregate_gpu_devices(devices: Sequence[GpuDeviceUsage]) -> tuple[float | None, MemoryUsage | None]:
    """Mean utilization and summed memory across the reported devices."""
    utils = [d.utilization_percent for d in devices if d.utilization_percent is not None]
    mean_util = sum(utils) / len(utils) if utils else None
    known = [d.memory for d in devices if d.memory is not None and d.memory.total_bytes > 0]
    total_mem = (
        MemoryUsage(used_bytes=sum(m.used_bytes for m in known), total_bytes=sum(m.total_bytes for m in known))
        if known
        else None
    )
    return mean_util, total_mem


def _run_progress_time_text(stats: TrainingPanelStats):
    """One ``elapsed · ~remaining`` line for the Run progress card."""
    from rich.text import Text

    elapsed = _format_duration(stats.elapsed_seconds)
    eta = _eta_seconds(stats)
    line = Text(f"{elapsed} elapsed", style="dim")
    if eta is not None:
        line.append(f" · ~{_format_duration(eta)} left", style="cyan")
    return line


def render_training_panel(stats: TrainingPanelStats, *, title: str = "rl", view: str = "overview"):
    if not _RICH:
        raise RuntimeError("rich is not available")
    from rich.text import Text

    if view not in ("overview", "timing", "system"):
        raise ValueError(f"unknown panel view {view!r}")
    progress = max(0.0, min(1.0, stats.iteration / max(stats.total_iterations, 1)))
    collect, learn = _timing_totals(stats)

    def card(label: str, body: Any, footer: Any = "") -> Panel:
        parts: list[Any] = [body]
        if footer:
            parts.append(footer)
        return Panel(Group(*parts), title=label, border_style="grey37", padding=(0, 1))

    # Overview keeps the enabled operator-facing cards on one row. Replay-buffer
    # occupancy remains available in the training/metrics data, but is not a
    # headline card.
    summary = Table.grid(expand=True, padding=(0, 1))
    # System health contains two side-by-side stacks (CPU/GPU and RAM/VRAM),
    # so give it 1.5x the width of the other cards instead of forcing each
    # value into a narrow half-column.
    for ratio in (2,) * (2 + stats.show_episode_summary + stats.show_throughput) + (3,):
        summary.add_column(ratio=ratio)
    load = stats.cpu_load

    def load_style(value: float | None) -> str:
        if value is None:
            return "dim"
        return "green" if value < 70.0 else "yellow" if value < 90.0 else "red"

    def memory_style(memory: MemoryUsage | None) -> str:
        if memory is None or memory.total_bytes <= 0:
            return "dim"
        ratio = memory.used_bytes / memory.total_bytes
        return "green" if ratio < 0.70 else "yellow" if ratio < 0.90 else "red"

    cpu_text = f"CPU {load.utilization_percent:.0f}%" if load is not None else "CPU n/a"
    progress_row = Table.grid(expand=True, padding=(0, 1))
    progress_row.add_column(ratio=1)
    progress_row.add_row(_prototype_bar(progress, width=18))
    # The overview/timing cards stay aggregate-only; per-device detail lives on
    # the dedicated System view so 8-GPU hosts don't blow up the card layout.
    devices = stats.gpu_devices or ()
    if devices:
        gpu_util, gpu_mem = _aggregate_gpu_devices(devices)
    else:
        gpu_util, gpu_mem = stats.gpu_utilization_percent, stats.gpu_memory_usage
    left_group = Group(
        Text(cpu_text, style=f"bold {load_style(load.utilization_percent if load else None)}"),
        Text(f"GPU {gpu_util:.0f}%" if gpu_util is not None else "GPU n/a", style=f"{load_style(gpu_util)}"),
    )
    right_group = Group(
        Text(f"RAM {_format_memory(stats.memory_usage)}", style=memory_style(stats.memory_usage)),
        Text(f"VRAM {_format_memory(gpu_mem)}", style=memory_style(gpu_mem)),
    )
    system_health = Table.grid(expand=True, padding=(0, 1))
    system_health.add_column(ratio=1)
    system_health.add_column(ratio=1)
    system_health.add_row(left_group, right_group)
    summary.add_row(
        card(
            f"Run progress ({progress * 100:.1f}%)",
            Group(
                Text(f"{stats.iteration:,}/{stats.total_iterations:,} iters", style="white"),
                progress_row,
                _run_progress_time_text(stats),
            ),
        ),
        *(
            [
                card(
                    "Episode stats",
                    Group(
                        Text(
                            f"return  {stats.mean_return:+.2f}" if _available(stats.mean_return) else "return  n/a",
                            style="bold green",
                        ),
                        Text(
                            f"length  {stats.mean_episode_length:.1f}"
                            if _available(stats.mean_episode_length)
                            else "length  n/a",
                            style="white",
                        ),
                    ),
                )
            ]
            if stats.show_episode_summary
            else []
        ),
        *(
            [
                card(
                    "Throughput",
                    Group(
                        Text(
                            f"{stats.steps_per_second:,.0f} env-steps/s"
                            if stats.steps_per_second is not None
                            else ("warming up" if stats.warming else "measuring…"),
                            style="bold cyan",
                        ),
                        Text(_iter_rate_text(stats), style="white"),
                    ),
                )
            ]
            if stats.show_throughput
            else []
        ),
        card(
            "Timing",
            Group(
                Text(f"Collect {collect:.1f} ms", style="bold yellow"),
                Text(f"Learn {learn:.1f} ms", style="magenta"),
            ),
        ),
        card("System health", system_health),
    )

    if view == "system":
        lower = Group(_prototype_system_page(stats, load_style, memory_style))
    elif view == "timing":
        timing_blocks: list[Any] = []
        columns = Table.grid(expand=True, padding=(0, 1))
        columns.add_column(ratio=1)
        columns.add_column(ratio=1)
        roots = stats.timings
        for index in range(0, len(roots), 2):
            row: list[Any] = []
            for offset in (0, 1):
                if index + offset >= len(roots):
                    row.append("")
                    continue
                root = roots[index + offset]
                row.append(
                    Panel(
                        _rich_timing_grid(root),
                        title=Text(
                            f"{root.name}  {_format_value(root.duration_ms)} ms"
                            if root.duration_ms is not None
                            else root.name
                        ),
                        border_style="grey37",
                        padding=(0, 1),
                    )
                )
            columns.add_row(*row)
        if roots:
            timing_blocks.append(columns)
        for name, values in _group_metrics(stats.timing_extras).items():
            timing_blocks.append(
                Panel(
                    _rich_compact_metric_grid(values, limit=None),
                    title=Text(f"{name} ({len(values)})"),
                    border_style="grey37",
                    padding=(0, 1),
                )
            )
        lower = Group(*timing_blocks) if timing_blocks else Text("timing details unavailable", style="grey70")
    else:
        lower = Group(
            *(
                Panel(
                    _rich_compact_metric_grid(values, limit=None),
                    title=Text(f"{name} ({len(values)})"),
                    border_style="grey37",
                    padding=(0, 1),
                )
                for name, values in _group_metrics(stats.metrics, hidden=stats.overview_hidden_metrics).items()
            )
        )
    blocks = [summary, lower, _prototype_tabs(stats, view)]
    if stats.checkpoint_path:
        blocks.insert(-1, Text(f"✓ saved checkpoint  {stats.checkpoint_path}", style="green"))
    # Let Rich use the actual terminal width.  The card bodies are intentionally
    # single-line so wide terminals gain space without introducing vertical gaps.
    return Panel(Group(*blocks), title=_strip_markup(title), border_style="cyan", padding=(0, 1))
