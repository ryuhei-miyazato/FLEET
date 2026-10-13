#!/usr/bin/env python3
"""Progress logging for the long-running fitting stages.

Two things this fixes.

**Buffering.** Under ``nohup`` stdout is a pipe, so Python block-buffers it and
progress arrives in 8 KB chunks — a job can look hung for ten minutes and then
dump everything at once. Every write here is flushed, so ``tail -f`` shows what
is happening as it happens.

**Silence.** Loading tens of thousands of feature pickles and running the
ensemble search are the slow parts and neither printed anything, so there was no
way to tell a slow job from a stuck one. Both now report a rate and a finish
estimate.
"""

from __future__ import annotations

import sys
import time
from typing import Iterable, Iterator


_START = time.perf_counter()


def elapsed() -> str:
    s = time.perf_counter() - _START
    h, rem = divmod(int(s), 3600)
    m, sec = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:d}:{sec:02d}"


def log(msg: str, indent: int = 0) -> None:
    """Timestamped, flushed line."""
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp} +{elapsed()}] {'  ' * indent}{msg}", flush=True)


def _fmt_eta(done: int, total: int, started: float) -> str:
    if done == 0:
        return "?"
    rate = done / (time.perf_counter() - started)
    if rate <= 0:
        return "?"
    remain = (total - done) / rate
    m, s = divmod(int(remain), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m{s:02d}s" if m else f"{s}s"


def track(
    items: Iterable,
    total: int | None = None,
    label: str = "",
    every: int | None = None,
    indent: int = 1,
    min_interval: float = 10.0,
) -> Iterator:
    """Wrap an iterable and report progress at a sane interval.

    Throttled by wall time as well as by count. A count-only rule floods the log
    when the loop turns out to be fast — twenty lines for a load that finished
    in half a second tells you nothing and buries the lines that matter. Nothing
    is printed at all unless the loop runs longer than ``min_interval``.
    """
    if total is None:
        try:
            total = len(items)  # type: ignore[arg-type]
        except TypeError:
            total = 0
    if every is None:
        every = max(1, (total or 1) // 20)
    started = time.perf_counter()
    last = started
    printed = False
    for i, item in enumerate(items, 1):
        yield item
        now = time.perf_counter()
        due = (i % every == 0) or i == total
        if due and (now - last >= min_interval or (i == total and printed)):
            rate = i / max(1e-9, now - started)
            log(f"{label} {i}/{total} ({rate:.0f}/s, eta {_fmt_eta(i, total, started)})",
                indent)
            last = now
            printed = True


class Stage:
    """Context manager announcing a phase and its duration."""

    def __init__(self, name: str, indent: int = 0) -> None:
        self.name = name
        self.indent = indent

    def __enter__(self) -> "Stage":
        self.t0 = time.perf_counter()
        log(f"=== {self.name}", self.indent)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        dt = time.perf_counter() - self.t0
        status = "done" if exc_type is None else f"FAILED ({exc_type.__name__})"
        log(f"=== {self.name}: {status} in {dt:.1f}s", self.indent)


def ensure_unbuffered() -> None:
    """Reconfigure stdout/stderr to line buffering if possible.

    Equivalent to running with ``python -u``, applied from inside so a forgotten
    flag does not cost a run's worth of visibility.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass


__all__ = ["log", "track", "Stage", "elapsed", "ensure_unbuffered"]
