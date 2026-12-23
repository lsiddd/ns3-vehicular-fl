# SPDX-License-Identifier: GPL-2.0-only
"""Wall-clock diagnostics kept separate from the simulated event stream."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from time import perf_counter


class Timings:
    """Accumulate per-operation wall times, including overlapping calls."""

    def __init__(self):
        self._lock = Lock()
        self._operations: dict[str, dict] = {}

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - start
            with self._lock:
                entry = self._operations.setdefault(name, {"calls": 0, "wall_s": 0.0})
                entry["calls"] += 1
                entry["wall_s"] += elapsed

    def snapshot(self) -> dict:
        with self._lock:
            return {name: entry.copy() for name, entry in self._operations.items()}
