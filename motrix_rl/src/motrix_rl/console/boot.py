# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared worker-startup rendering, independent of terminal session ownership."""

from __future__ import annotations

import math
import os
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

_LOG_TAIL_PLACEHOLDER = "(waiting for worker logs…)"


@dataclass(frozen=True, slots=True)
class BootWorker:
    """One worker's display identity: a table row and its log tail source.

    Spawn fixes both facts for the whole startup phase, so callers build the
    worker list once. Readiness is a per-refresh fact passed to ``render``.
    """

    name: str
    log_path: Path | None = None


def boot_worker_status(worker: BootWorker, ready: Collection[str], started: bool) -> str:
    """Derive one worker's row status from the caller's startup facts."""
    if started:
        return "starting"
    return "ready" if worker.name in ready else "booting"


def worker_log_tail(
    log_dir: Path,
    log_names: Sequence[str],
    max_lines: int = 4,
    line_width: int = 120,
    per_file: int = 2,
    wrap: bool = False,
) -> Text:
    """Read bounded log tails in the supplied order, capped in display lines.

    Missing logs are expected while workers start. Wrapped continuation lines
    count towards the same cap, keeping terminal frame geometry stable.
    """
    from rich.text import Text

    display: list[str] = []
    for name in log_names:
        path = Path(log_dir) / name
        try:
            with path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                size = stream.tell()
                stream.seek(max(0, size - 8192))
                chunk = stream.read().decode(errors="replace")
        except OSError:
            continue
        tail = [line for line in chunk.splitlines() if line.strip()][-per_file:]
        for line in tail:
            if wrap:
                display.extend(line[start : start + line_width] for start in range(0, len(line), line_width))
            else:
                display.append(line[:line_width])
    return Text("\n".join(display[-max_lines:]) or _LOG_TAIL_PLACEHOLDER, style="dim")


class BootPanel:
    """Render fixed-height boot/handoff frames using a borrowed console.

    The caller owns worker readiness and the Console/Live lifecycle. A reserved
    message row keeps boot and handoff frames identical in height; workers
    without logs still appear in the status table but need no log cell.
    """

    def __init__(self, title: str, console: Console) -> None:
        self._title = title
        self.console = console

    def _worker_panel(self, name: str, path: Path, lines: int, width: int) -> Panel:
        from rich.panel import Panel
        from rich.text import Text

        text = worker_log_tail(path.parent, [path.name], lines, width, per_file=lines, wrap=True)
        body = text.plain.splitlines()
        body += [""] * (lines - len(body))
        return Panel(
            Text("\n".join(body), style="dim"),
            title=Text(name),
            border_style="dim",
            expand=True,
            height=lines + 2,
        )

    def render(
        self, workers: Sequence[BootWorker], *, ready: Collection[str] = (), started: bool = False, message: str = ""
    ) -> Panel:
        """Render one terminal-height frame without creating or updating a Live.

        Row status derives from the caller's facts: ``started`` flips everyone
        past the barrier, otherwise membership in ``ready`` marks readiness.
        """
        from rich.console import Group
        from rich.layout import Layout
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        inner_width = max(1, self.console.width - 4)
        table_lines = len(workers) + 5
        table = Table(expand=True, width=inner_width)
        table.add_column("worker")
        table.add_column("status")
        for worker in workers:
            status = boot_worker_status(worker, ready, started)
            label, style = {
                "booting": ("booting…", "dim"),
                "ready": ("ready", "green"),
                "starting": ("starting", "yellow"),
            }[status]
            table.add_row(Text(worker.name), Text(label, style=style))

        log_workers = [(worker.name, worker.log_path) for worker in workers if worker.log_path is not None]
        logs = Layout(Text(""), name="logs")
        if log_workers:
            columns = math.ceil(math.sqrt(len(log_workers)))
            rows_count = math.ceil(len(log_workers) / columns)
            region_lines = max(rows_count * 3, self.console.height - 2 - table_lines)
            lines = max(1, region_lines // rows_count - 2)
            width = max(1, inner_width // columns - 4)
            rows = []
            for start in range(0, len(log_workers), columns):
                row = Layout()
                row.split_row(
                    *(
                        Layout(self._worker_panel(name, path, lines, width))
                        for name, path in log_workers[start : start + columns]
                    )
                )
                rows.append(row)
            logs.split_column(*rows)
        layout = Layout()
        layout.split_column(
            logs,
            Layout(Group(table, Text(message, style="dim", no_wrap=True, overflow="ellipsis")), size=table_lines),
        )
        return Panel(layout, title=self._title, border_style="cyan", padding=(0, 1), height=self.console.height)
