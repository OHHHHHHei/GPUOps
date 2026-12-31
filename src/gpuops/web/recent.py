"""Windowed throughput from the latest segment of cumulative compute reports."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from gpuops.compute import PREFIX, parse_record, record_issue
from gpuops.progress import ANSI

WINDOW_SECONDS = 300
MIN_WINDOW_SECONDS = 120
MAX_GAP_SECONDS = 90
DROP_PERCENT = 30


@dataclass(frozen=True)
class _Point:
    timestamp: float
    elapsed: float
    flops: float

    def rate_since(self, earlier: _Point) -> float:
        return (self.flops - earlier.flops) / (self.elapsed - earlier.elapsed) / 1e12


def _rounded(value: float) -> float:
    return float(f"{value:.4g}")


@dataclass
class RecentCompute:
    """One series per launch. A new emitter can reuse a phase name and precision."""

    _key: tuple[str, str] | None = None
    _points: list[_Point] = field(default_factory=list)

    def add(self, compute: dict[str, Any]) -> None:
        if "tflops_per_second" not in compute:
            return
        point = _Point(
            datetime.fromisoformat(compute["observed_at"]).timestamp(),
            compute["elapsed_seconds"],
            compute["flops"],
        )
        key = compute["phase"], compute["precision"]
        if self._key != key:
            self._points.clear()
            self._key = key
        self._append(point)

    def _append(self, point: _Point) -> None:
        points = self._points
        if points:
            last = points[-1]
            if last == point:
                return
            gap = point.timestamp - last.timestamp
            elapsed = point.elapsed - last.elapsed
            # Within one segment the wall clock and the emitter advance together.
            # Allow small rounding differences in the two clocks.
            if (
                not 0 < gap <= MAX_GAP_SECONDS
                or elapsed <= 0
                or abs(gap - elapsed) > 2
                or point.flops < last.flops
                or not math.isfinite(point.rate_since(last))
            ):
                points.clear()
        points.append(point)
        while point.elapsed - points[0].elapsed > 2 * WINDOW_SECONDS:
            points.pop(0)

    @property
    def needs_history(self) -> bool:
        return len(self._points) == 1

    def seed(self, content: str, started_at: datetime) -> None:
        """Backfill a cold window only from this launch's already sampled log.

        The Worker owns the latest counter. Stop walking back at the first
        segment boundary, including a change away and back to the same phase.
        """
        latest = self._points[-1]
        previous = []
        for line in reversed(content.splitlines()):
            if PREFIX not in line:
                continue
            record = parse_record(ANSI.sub("", line))
            if not record or record_issue(record, started_at.timestamp(), latest.timestamp):
                continue
            if record.timestamp >= latest.timestamp - 0.001:
                continue
            if (record.phase, record.precision) != self._key:
                break
            if latest.timestamp - record.timestamp > 2 * WINDOW_SECONDS:
                break
            if not record.elapsed_seconds or not record.flops:
                break
            previous.append(
                _Point(record.timestamp, round(record.elapsed_seconds, 3), record.flops)
            )
        self._points.clear()
        for point in reversed(previous):
            self._append(point)
        self._append(latest)

    def view(self, now: datetime, peak: float | None) -> dict[str, Any] | None:
        points = self._points
        if not points or now.timestamp() - points[-1].timestamp > MAX_GAP_SECONDS:
            return None
        end = points[-1]
        first = next(i for i, p in enumerate(points) if end.elapsed - p.elapsed <= WINDOW_SECONDS)
        start = points[first]
        seconds = end.elapsed - start.elapsed
        if seconds < MIN_WINDOW_SECONDS:
            return None
        # Weight uneven sampling intervals by duration, not number of samples.
        rate = end.rate_since(start)
        result: dict[str, Any] = {
            "tflops_per_second": _rounded(rate),
            "seconds": round(seconds, 1),
            "trend": [
                _rounded(points[i].rate_since(points[i - 1])) for i in range(first + 1, len(points))
            ],
        }
        if peak:
            result["mfu_percent"] = _rounded(rate / peak * 100)
        previous = next(p for p in points if start.elapsed - p.elapsed <= WINDOW_SECONDS)
        if start.elapsed - previous.elapsed >= MIN_WINDOW_SECONDS:
            baseline = start.rate_since(previous)
            if baseline > 0 and rate * 100 <= baseline * (100 - DROP_PERCENT):
                result["drop_percent"] = round(100 * (1 - rate / baseline), 1)
        return result
