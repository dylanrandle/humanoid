"""Logging configuration and stderr capture for the humanoid project."""

import logging
import os
import select
import sys
import threading
from collections.abc import Callable
from logging.handlers import QueueHandler
from multiprocessing.queues import Queue

LOG_FORMAT = "[%(levelname)s] %(asctime)s %(processName)s %(filename)s:%(lineno)d: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str = "INFO",
) -> None:
    formatter = create_log_formatter()

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    root_logger.handlers.clear()

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    # Add handler to root logger
    root_logger.addHandler(console_handler)


def setup_queue_logging(log_queue: Queue[logging.LogRecord]) -> None:
    """Send all child-process records to the parent logging listener."""
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(QueueHandler(log_queue))


def create_log_formatter() -> logging.Formatter:
    return logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


class StderrCapture:
    """Tee process-wide fd 2 to its original destination and a line callback.

    Enable only in a process entry point. The callback must not write to stderr.
    """

    def __init__(self, emit: Callable[[str], None], *, max_line_bytes: int) -> None:
        self._emit = emit
        self._max_line_bytes = max_line_bytes
        self._stop = threading.Event()
        self._original = os.dup(2)
        self._inheritable = os.get_inheritable(2)
        self._reader, writer = os.pipe()
        os.set_blocking(self._reader, False)
        os.dup2(writer, 2, inheritable=True)
        os.close(writer)
        self._thread = threading.Thread(target=self._read, daemon=True, name="stderr-log")
        self._thread.start()

    def _read(self) -> None:
        pending = b""
        while True:
            ready, _, _ = select.select([self._reader], [], [], 0.1)
            if not ready:
                if self._stop.is_set():
                    break
                continue
            chunk = os.read(self._reader, 4096)
            if not chunk:
                break
            # Preserve stderr in the terminal/journal independently of log levels.
            remaining = memoryview(chunk)
            while remaining:
                remaining = remaining[os.write(self._original, remaining) :]
            pending += chunk
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                self._emit(line.decode("utf-8", errors="replace"))
            # Bound buffering for native output without line breaks.
            if len(pending) >= self._max_line_bytes:
                self._emit(pending.decode("utf-8", errors="replace"))
                pending = b""
        if pending:
            self._emit(pending.decode("utf-8", errors="replace"))

    def close(self) -> None:
        os.dup2(self._original, 2, inheritable=self._inheritable)
        self._stop.set()
        self._thread.join()
        os.close(self._reader)
        os.close(self._original)
