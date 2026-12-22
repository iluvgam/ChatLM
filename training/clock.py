"""Wall-clock budget for a training session.

Kaggle kills a notebook the moment its session limit is reached and then saves nothing,
so every stage asks the clock how much time is left and plans within it. The session
start is written to a marker file: restarting the kernel does not reset the budget,
because the VM (and Kaggle's timer) keeps running.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


@dataclass
class Clock:
    start: float
    budget: float

    @classmethod
    def create(cls, budget_seconds: float, work_dir: str | os.PathLike) -> "Clock":
        """Starts (or resumes) the session clock of this VM."""
        budget_seconds = float(os.environ.get("CHATLM_BUDGET_SECONDS", budget_seconds))
        marker = Path(work_dir) / "session_start.txt"
        forced = os.environ.get("CHATLM_SESSION_START")
        if forced:  # explicit override, unix timestamp
            start = float(forced)
        elif marker.exists():
            try:
                start = float(marker.read_text().strip())
            except ValueError:
                start = time.time()
        else:
            start = time.time()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(start))
        return cls(start=start, budget=budget_seconds)

    @property
    def elapsed(self) -> float:
        return time.time() - self.start

    @property
    def remaining(self) -> float:
        return self.budget - self.elapsed

    def until(self, fraction: float) -> float:
        """Seconds left before `fraction` of the budget has elapsed (never negative)."""
        return max(0.0, self.start + fraction * self.budget - time.time())

    def summary(self) -> str:
        return (f"session elapsed {format_duration(self.elapsed)} of "
                f"{format_duration(self.budget)} | remaining {format_duration(self.remaining)}")
