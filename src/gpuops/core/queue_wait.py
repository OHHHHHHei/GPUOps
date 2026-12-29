"""Sample queue blockers without rewriting job records or their SQLite index."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import AwareDatetime, Field, FiniteFloat

from gpuops.file_io import atomic_write_bytes
from gpuops.models import JobRecord, StrictModel

logger = logging.getLogger(__name__)
SAVE_INTERVAL = timedelta(seconds=60)
MAX_SAMPLE_GAP = timedelta(seconds=75)


class _Counts(StrictModel):
    through: AwareDatetime
    blockers: dict[str, FiniteFloat] = Field(default_factory=dict)


def _load(path: Path) -> _Counts | None:
    try:
        return _Counts.model_validate_json(path.read_bytes())
    except (OSError, ValueError):
        return None


def queue_wait(root: Path, job: JobRecord) -> dict[str, object] | None:
    """Lifetime wait until lease, distinct from the time the launcher spends starting."""
    sample = _load(root / "waits" / f"{job.run_id}.json")
    if not sample or not sample.blockers:
        return None
    end = job.allocation.leased_at if job.allocation else job.finished_at or sample.through
    elapsed = max(0.0, (end - job.created_at).total_seconds())
    measured = sum(sample.blockers.values())
    if measured > elapsed + 0.001 or any(v < 0 for v in sample.blockers.values()):
        return None
    summary: dict[str, object] = {
        "wait_seconds": round(elapsed, 3),
        "blocker_seconds": {k: round(v, 3) for k, v in sample.blockers.items()},
    }
    if not job.allocation and not job.finished_at:
        summary["as_of"] = sample.through.isoformat()
    if elapsed - measured >= 0.001:
        summary["unobserved_seconds"] = round(elapsed - measured, 3)
    return summary


@dataclass
class _Waiting:
    counts: _Counts
    reason: str
    last_attempt: datetime | None = None


class QueueWaitTracker:
    """One scheduler owns these counters. Never charge a gap across a restart."""

    def __init__(self, root: Path):
        self.directory = root / "waits"
        self._waiting: dict[str, _Waiting] = {}

    def observe(self, reasons: dict[str, str | None], now: datetime) -> None:
        # A job absent from the next queue snapshot may have been cancelled
        # between samples. Its final partial interval cannot be attributed.
        for run_id in self._waiting.keys() - reasons.keys():
            self._save(run_id, self._waiting.pop(run_id))
        for run_id, reason in reasons.items():
            state = self._waiting.get(run_id)
            if state is None:
                if reason is None:
                    continue  # Leased on the first pass.
                counts = _load(self.directory / f"{run_id}.json") or _Counts(through=now)
                counts.through = now
                self._waiting[run_id] = _Waiting(counts, reason)
                continue
            counts = state.counts
            span = now - counts.through
            if timedelta(0) < span <= MAX_SAMPLE_GAP:
                totals = counts.blockers
                totals[state.reason] = totals.get(state.reason, 0.0) + span.total_seconds()
            counts.through = now
            if reason is None:
                self._save(run_id, self._waiting.pop(run_id))
                continue
            if (
                state.last_attempt is None
                or reason != state.reason
                or now - state.last_attempt >= SAVE_INTERVAL
            ):
                self._save(run_id, state)
            state.reason = reason

    def _save(self, run_id: str, state: _Waiting) -> None:
        if not state.counts.blockers:
            return
        # Throttle failed writes too, particularly when the state disk is full.
        state.last_attempt = state.counts.through
        try:
            self.directory.mkdir(exist_ok=True, mode=0o700)
            atomic_write_bytes(
                self.directory / f"{run_id}.json",
                state.counts.model_dump_json().encode(),
                durable=False,
            )
        except OSError as error:
            logger.warning("Could not save queue observations for %s: %s", run_id, error)
