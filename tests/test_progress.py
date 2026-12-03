import io
from threading import Event

import pytest

from rlbppred import progress


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


def test_redirected_progress_emits_only_plain_stage_logs():
    output = io.StringIO()
    p = progress.Progress(stream=output)
    with p.stage("Downloading rlbp.zip", 10, transfer=True) as advance:
        for _ in range(10):
            advance(1)
    with p.stage("Verifying model", 3) as advance:
        advance(3)
    assert output.getvalue().splitlines() == [
        "Downloading rlbp.zip...", "Downloading rlbp.zip: done",
        "Verifying model...", "Verifying model: done",
    ]
    assert "\r" not in output.getvalue()


def test_tty_transfer_counts_bytes_and_shows_live_speed_and_eta(monkeypatch):
    output = FakeTTY()
    now = 12.0
    monkeypatch.setattr(progress, "monotonic", lambda: now)
    p = progress.Progress(stream=output)

    with p.stage("Downloading rlbp.zip", 4 * 1024**2, transfer=True) as advance:
        now += 0.5
        advance(1024**2)
        line = output.getvalue().split("\r")[-1]
        assert "25%" in line
        assert "1.0 MiB/4.0 MiB" in line
        assert "2.0 MiB/s" in line and "ETA " in line
        now += 0.5
        advance(3 * 1024**2)
        assert "100% 4.0 MiB/4.0 MiB finalizing..." in output.getvalue()

    assert "100% 4.0 MiB/4.0 MiB done" in output.getvalue()
    assert output.getvalue().endswith("\n")


def test_tty_heartbeat_redraws_while_the_caller_waits():
    redraw = Event()

    class WaitingTTY(FakeTTY):
        waiting_updates = 0

        def write(self, text):
            if "waiting for data" in text:
                self.waiting_updates += 1
                if self.waiting_updates >= 2:
                    redraw.set()
            return super().write(text)

    output = WaitingTTY()
    p = progress.Progress(stream=output)
    with p.stage("Downloading rlbp.zip", 1, transfer=True) as advance:
        assert redraw.wait(3), "The progress line must refresh without any data updates"
        assert "ETA" not in output.getvalue()
        advance(1)


def test_tty_failure_finishes_line_without_claiming_success():
    output = FakeTTY()
    p = progress.Progress(stream=output)
    with pytest.raises(ValueError):
        with p.stage("Verifying ZIP", 300) as advance:
            advance(299)
            raise ValueError("checksum mismatch")
    assert "99%" in output.getvalue()
    assert "failed\n" in output.getvalue()
    assert "100%" not in output.getvalue() and "done" not in output.getvalue()


def test_nested_terminal_progress_restores_parent_stage():
    output = FakeTTY()
    p = progress.Progress(stream=output)
    with p.stage("Installing MLP", 4) as advance:
        advance(1)
        with p.stage("Verifying ZIP", 1) as inner:
            inner(1)
        p.message("Diagnostic")
        advance(3)
    text = output.getvalue()
    assert "Verifying ZIP" in text and text.count("Installing MLP") >= 3
    assert "\nDiagnostic\n" in text
    assert text.endswith("100% 4 B/4 B done\n")


def test_disabled_progress_is_silent_even_for_tty():
    output = FakeTTY()
    p = progress.Progress(enabled=False, stream=output)
    p.message("Not displayed")
    with p.stage("Downloading", 2, transfer=True) as advance:
        advance(2)
    assert output.getvalue() == ""


def test_tty_width_zero_falls_back_to_standard_width(monkeypatch):
    class ZeroWidthTTY(FakeTTY):
        def fileno(self):
            return 42

    monkeypatch.setattr(progress.os, "get_terminal_size", lambda _: progress.os.terminal_size((0, 0)))
    output = ZeroWidthTTY()
    p = progress.Progress(stream=output)
    with p.stage("Installing MLP", 4) as advance:
        advance(4)
    assert "Installing MLP [############] 100% 4 B/4 B done" in output.getvalue()
