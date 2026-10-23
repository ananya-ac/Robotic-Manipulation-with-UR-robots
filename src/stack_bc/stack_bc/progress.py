"""Terminal progress display for long collection runs (stack_bc.collect).

quiet_output(log_path) moves file descriptors 1 and 2 - everything MoveIt / rclcpp / rclpy / print()
writes, native code included - into an append-mode log file, and returns a stream on the ORIGINAL
terminal. ProgressBar draws a tqdm-style status line on that stream, refreshed once a second, with
one permanent line per finished episode above it. Nothing is discarded: the full output is in the log.
"""

import os
import shutil
import sys
import threading
import time

BLOCKS = " ▏▎▍▌▋▊▉█"


def quiet_output(log_path):
    """Redirect fds 1/2 to log_path; return a line-buffered text stream on the old stdout."""
    sys.stdout.flush()
    sys.stderr.flush()
    term = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8", errors="replace")
    log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    os.close(log_fd)
    return term


def _hms(seconds):
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "--:--:--"
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _bar(frac, width):
    frac = min(max(frac, 0.0), 1.0)
    full, rem = divmod(frac * width, 1)
    full = int(full)
    part = BLOCKS[int(rem * (len(BLOCKS) - 1))] if full < width else ""
    return "█" * full + part + " " * (width - full - len(part))


class ProgressBar:
    """tqdm-style display for 'add N successful episodes'. Call start_episode(seed) before each
    attempt and end_episode(...) after it; close() at the end."""

    def __init__(self, stream, total, dataset_episodes, name="collect"):
        self.stream, self.total, self.name = stream, total, name
        self.tty = stream.isatty()
        self.dataset = dataset_episodes
        self.added = self.failed = 0
        self.attempt_times = []
        self.seed = None
        self.t_start = self.t_episode = time.time()
        self.last = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        if self.tty:
            threading.Thread(target=self._refresh, daemon=True).start()
        self.write(f"{name}: adding {total} episodes (dataset has {dataset_episodes}); "
                   f"full output in the log")

    def _status(self):
        now = time.time()
        attempts = self.added + self.failed
        avg = sum(self.attempt_times) / len(self.attempt_times) if self.attempt_times else None
        rate = self.added / attempts if attempts else None
        eta = (self.total - self.added) / rate * avg if (avg and rate) else None
        cols = shutil.get_terminal_size((120, 20)).columns
        left = f"{self.name} {self.added}/{self.total} "
        right = (f" {100 * self.added / self.total:3.0f}% | ok {self.added} fail {self.failed} | "
                 f"ds {self.dataset} | ep {'#' + str(self.seed) if self.seed is not None else '-'} "
                 f"{_hms(now - self.t_episode)} | avg {f'{avg:.0f}s' if avg else '--'} | "
                 f"{_hms(now - self.t_start)} < {_hms(eta)}")
        width = max(10, min(40, cols - len(left) - len(right) - 3))
        return (left + "|" + _bar(self.added / self.total if self.total else 1, width) + "|" + right)[:cols - 1]

    def _draw(self):
        if self.tty:
            self.stream.write("\r\033[K" + self._status())
            self.stream.flush()

    def _refresh(self):
        while not self._stop.wait(1.0):
            with self._lock:
                self._draw()

    def write(self, line):
        """Print a permanent line above the bar."""
        with self._lock:
            self.stream.write(("\r\033[K" if self.tty else "") + line + "\n")
            self._draw()

    def start_episode(self, seed):
        with self._lock:
            self.seed, self.t_episode = seed, time.time()
            self._draw()

    def end_episode(self, success, line):
        self.attempt_times.append(time.time() - self.t_episode)
        if success:
            self.added += 1
            self.dataset += 1
        else:
            self.failed += 1
        self.write(line)

    def close(self, final_line=None):
        self._stop.set()
        with self._lock:
            self.seed = None
            self._draw()
            self.stream.write("\n" if self.tty else "")
            if final_line:
                self.stream.write(final_line + "\n")
            self.stream.flush()
