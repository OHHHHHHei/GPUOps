"""Read the explicit GPUOps progress records written to job stdout.

The Web console and the Worker share this module, so it needs only the
standard library.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

PREFIX = "GPUOPS_PROGRESS "
FIELDS = {"phase", "current", "total", "elapsed_seconds", "timestamp"}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
STALE_SECONDS = 600

Outcome = Literal[
    "estimated",
    "invalid_sample_time",
    "invalid_record",
    "before_start",
    "future_record",
    "unknown_total",
    "complete",
    "stale",
    "too_few_reports",
    "overdue",
    "invalid_rate",
]


@dataclass(frozen=True, slots=True)
class ProgressRecord:
    phase: str
    current: int
    total: int | None
    elapsed_seconds: float
    timestamp: float


@dataclass(frozen=True, slots=True)
class Assessment:
    """The latest record, or None if it cannot be trusted, and any phase ETA."""

    outcome: Outcome
    record: ProgressRecord | None = None
    end: float | None = None
    seconds_per_unit: float | None = None


def parse_record(line: str) -> ProgressRecord | None:
    """Validate one protocol line before it can affect a counter or estimate."""
    if not line.startswith(PREFIX):
        return None
    try:
        value = json.loads(line[len(PREFIX) :])
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != FIELDS:
        return None
    phase, current, total = value["phase"], value["current"], value["total"]
    if not isinstance(phase, str) or not 0 < len(phase) <= 80:
        return None
    if type(current) is not int or current < 0:
        return None
    if total is not None and (type(total) is not int or total <= 0 or total < current):
        return None
    try:
        phase.encode()  # JSON may hold half a surrogate pair, which cannot be printed.
        elapsed, timestamp = (_number(value[key]) for key in ("elapsed_seconds", "timestamp"))
    except (TypeError, ValueError, OverflowError):
        return None
    if elapsed < 0 or iso(timestamp) is None:
        return None
    return ProgressRecord(phase, current, total, elapsed, timestamp)


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise TypeError
    return float(value)


def iso(timestamp: float) -> str | None:
    try:
        return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError):
        return None


def assess(
    lines: Sequence[str], *, started_at: float, sampled_at: float, now: float
) -> Assessment | None:
    """Return None only when no line starts with the progress prefix."""
    lines = [line for line in lines if line.startswith(PREFIX)]
    if not lines:
        return None
    if not all(math.isfinite(value) for value in (started_at, sampled_at, now)):
        return Assessment("invalid_sample_time")

    records = [parse_record(line) for line in lines]
    latest = records[-1]
    if latest is None:
        return Assessment("invalid_record")
    if latest.timestamp < started_at - 2:
        return Assessment("before_start")
    if latest.timestamp > min(sampled_at, now) + 5:
        return Assessment("future_record")
    if latest.total is None:
        return Assessment("unknown_total", latest)
    if latest.current == latest.total:
        return Assessment("complete", latest)
    if now - latest.timestamp > STALE_SECONDS:
        return Assessment("stale", latest)

    # Walk backwards only through the current reporting session. A malformed
    # record, phase/total change, or clock/counter reset is a hard boundary.
    series = [latest]
    for previous in reversed(records[:-1]):
        current = series[-1]
        if (
            previous is None
            or previous.timestamp < started_at - 2
            or (previous.phase, previous.total) != (current.phase, current.total)
            or previous.current > current.current
            or previous.elapsed_seconds > current.elapsed_seconds
            or previous.timestamp > current.timestamp
        ):
            break
        series.append(previous)
    series.reverse()
    deltas = []
    last_change = series[0]
    for record in series[1:]:
        if record.current > last_change.current:
            elapsed = record.elapsed_seconds - last_change.elapsed_seconds
            if elapsed > 0:
                try:
                    deltas.append(elapsed / (record.current - last_change.current))
                except OverflowError:
                    return Assessment("invalid_rate", latest)
            last_change = record
    if not deltas:
        return Assessment("too_few_reports", latest)
    seconds = statistics.median(deltas[-5:])
    try:
        # Repeated counters refresh observation time without restarting the unit
        # interval or moving the completion time anchored to the last advance.
        end = last_change.timestamp + (latest.total - latest.current) * seconds
    except OverflowError:
        return Assessment("invalid_rate", latest)
    if iso(end) is None:
        return Assessment("invalid_rate", latest)
    if end <= now:
        return Assessment("overdue", latest)
    return Assessment("estimated", latest, end, seconds)


def job_progress(
    lines: Sequence[str], *, started_at: float, now: float, running: bool
) -> dict[str, Any] | None:
    """Describe the last valid record of one run, without guessing for an ended job."""
    lines = [ANSI.sub("", line) for line in lines if PREFIX in line]
    assessment = assess(lines, started_at=started_at, sampled_at=now, now=now)
    if assessment is None:
        return None
    record = assessment.record
    if record is None:
        # A killed job can leave half a record. Its earlier reports still count.
        record = next(
            (
                item
                for line in reversed(lines)
                if line.startswith(PREFIX)
                and (item := parse_record(line)) is not None
                and started_at - 2 <= item.timestamp <= now + 5
            ),
            None,
        )
    if record is None:
        return None
    progress: dict[str, Any] = {
        "phase": record.phase,
        "current": record.current,
        "total": record.total,
        "observed_at": iso(record.timestamp),
        "eta_status": assessment.outcome if running else "not_running",
    }
    if running:
        if now - record.timestamp > STALE_SECONDS:
            progress["stale"] = True
        if assessment.end is not None:
            progress["eta_seconds"] = round(assessment.end - now, 1)
    return progress
