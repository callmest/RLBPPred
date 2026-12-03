"""Terminal-only rendering for the explicit setup workflow."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import os
import sys
from threading import Event, Lock, Thread
from time import monotonic


def _size(count):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if count < 1024 or unit == "GiB":
            return f"{int(count)} B" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024


def _eta(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}:{seconds:02d}"


@dataclass
class _Stage:
    label: str
    total: int | None
    transfer: bool
    started: float
    completed: int = 0
    last_data: float = 0
    last_render: float = 0
    samples: deque = field(default_factory=deque)

    def __post_init__(self):
        self.last_data = self.started
        self.samples.append((self.started, 0))


class Progress:
    """Render stage updates on stderr, without disturbing stdout results.

    In a terminal, a download stage refreshes even while reading the network
    is blocked. Redirected stderr instead receives plain start/end messages.
    """

    def __init__(self, *, enabled=True, stream=None):
        self._enabled = enabled
        self._stream = sys.stderr if stream is None else stream
        try:
            self._tty = bool(enabled and self._stream.isatty())
        except (AttributeError, OSError, ValueError):
            self._tty = False
        self._lock = Lock()
        self._active = None
        self._line_width = 0

    def _write(self, text):
        if self._enabled:
            try:
                self._stream.write(text)
                self._stream.flush()
            except (AttributeError, OSError, ValueError):
                # Progress is diagnostic only (for example, a pipe may close).
                self._enabled = False

    def _columns(self):
        try:
            columns = os.get_terminal_size(self._stream.fileno()).columns
            return columns - 1 if columns > 1 else 79
        except (AttributeError, OSError, ValueError):
            return 79

    def _end_line(self):
        if self._line_width:
            self._write("\n")
            self._line_width = 0

    def _render(self, stage, now, outcome=None):
        if not self._enabled:
            return
        stage.last_render = now
        width = self._columns()
        stats = ""
        bar = ""
        if stage.total is not None:
            ratio = min(stage.completed / stage.total, 1) if stage.total else 1
            filled = int(ratio * 12)
            bar = " [" + "#" * filled + "-" * (12 - filled) + "]"
            stats = f" {int(100 * ratio):3d}% {_size(stage.completed)}/{_size(stage.total)}"
        if outcome is not None:
            stats += f" {outcome}"
        elif stage.transfer:
            stage.samples.append((now, stage.completed))
            while len(stage.samples) > 1 and stage.samples[1][0] <= now - 5:
                stage.samples.popleft()
            first_time, first_bytes = stage.samples[0]
            speed = (stage.completed - first_bytes) / max(now - first_time, 0.001)
            if stage.total is not None and stage.completed >= stage.total:
                stats += " finalizing..."
            elif not stage.completed or now - stage.last_data >= 3:
                stats += f" waiting for data ({int(now - stage.last_data)}s)"
            elif speed > 0:
                stats += f" {_size(speed)}/s"
                if stage.total is not None and stage.completed < stage.total:
                    stats += f" ETA {_eta((stage.total - stage.completed) / speed)}"
        elif stage.total is None:
            stats += " ..."

        # Shorten the label before dropping the bar, leaving room for stats.
        space = width - len(stats) - len(bar)
        if space < 10:
            bar = ""
            space = width - len(stats)
        line = (stage.label[:max(0, space)] + bar + stats)[:width]
        self._write("\r" + line.ljust(min(width, self._line_width)))
        self._line_width = len(line)

    def message(self, text):
        """Write a complete log line, then restore any active terminal stage."""
        with self._lock:
            self._end_line()
            self._write(f"{text}\n")
            if self._tty and self._active is not None:
                self._render(self._active, monotonic())

    def _heartbeat(self, stage, stop):
        while not stop.wait(0.5):
            with self._lock:
                if self._active is stage:
                    self._render(stage, monotonic())

    @contextmanager
    def stage(self, label, total=None, *, transfer=False):
        """Yield a callback that adds the number of bytes actually processed."""
        if not self._enabled:
            yield lambda delta: None
            return

        now = monotonic()
        stage = _Stage(label, total, transfer, now)
        with self._lock:
            parent = self._active
            self._end_line()
            self._active = stage
            if self._tty:
                self._render(stage, now)
            else:
                self._write(f"{label}...\n")
        stop = Event()
        timer = None

        def advance(delta):
            if not self._tty or not delta:
                return
            with self._lock:
                now = monotonic()
                stage.completed += delta
                stage.last_data = now
                if self._active is stage and now - stage.last_render >= 0.25:
                    self._render(stage, now)

        outcome = "failed"
        try:
            if self._tty and transfer:
                timer = Thread(target=self._heartbeat, args=(stage, stop), daemon=True)
                timer.start()
            yield advance
            outcome = "done"
        finally:
            stop.set()
            if timer is not None and timer.ident is not None:
                timer.join()
            with self._lock:
                if self._tty:
                    self._render(stage, monotonic(), outcome)
                    self._end_line()
                else:
                    self._write(f"{label}: {outcome}\n")
                self._active = parent
                if self._tty and parent is not None:
                    self._render(parent, monotonic())
