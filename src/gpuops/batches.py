"""Local batch plans. A plan precedes transport, the journal owns remote identity."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field

from gpuops.cli_errors import CommandError
from gpuops.contracts import RunId, is_valid_run_id
from gpuops.control import JournalState, RemoteTarget, SubmissionJournal
from gpuops.file_io import atomic_write_bytes
from gpuops.models import JobRecord, JobSpec, StrictModel, experiment_fields, utc_now
from gpuops.watch import (
    JobKey,
    WatchRound,
    WatchTransport,
    flag_reused_results,
    job_outcome,
)


def local_batches() -> BatchStore:
    from gpuops.control import SubmissionJournal, journal_directory

    return BatchStore(SubmissionJournal(journal_directory()))


class BatchItem(StrictModel):
    file: str
    run_id: RunId
    spec: JobSpec | None = None
    error: dict[str, Any] | None = None


class Batch(StrictModel):
    batch_id: RunId
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    items: list[BatchItem] = Field(default_factory=list)
    note: str | None = None
    note_at: datetime | None = None
    needs_user: bool = False

    def summary(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "projects": sorted({item.spec.project for item in self.items if item.spec}),
            "count": len(self.items),
            "note": self.note,
            "note_at": self.note_at.isoformat() if self.note_at else None,
            "needs_user": self.needs_user,
        }


def scan_batches(directory: Path) -> tuple[list[Batch], list[str]]:
    batches = []
    invalid = []
    for path in directory.glob("*.json"):
        try:
            batches.append(Batch.model_validate_json(path.read_bytes()))
        except (ValueError, OSError):
            invalid.append(path.stem)
    return batches, sorted(invalid)


class BatchStore:
    def __init__(self, journal: SubmissionJournal):
        self.journal = journal
        self.directory = journal.directory / "batches"

    def _path(self, batch_id: str) -> Path:
        if (
            not is_valid_run_id(batch_id)
            or batch_id.startswith("-")
            or batch_id in {"list", "resume", "note"}
        ):
            raise CommandError(
                "invalid_argument",
                "invalid or reserved batch ID",
            )
        return self.directory / f"{batch_id}.json"

    def get(self, batch_id: str) -> Batch:
        try:
            return Batch.model_validate_json(self._path(batch_id).read_bytes())
        except FileNotFoundError as error:
            raise CommandError("batch_not_found", f"no local batch {batch_id!r}") from error

    def summaries(self, project: str | None) -> dict[str, Any]:
        plans, invalid = scan_batches(self.directory)
        entries = [
            batch.summary() for batch in sorted(plans, key=lambda b: b.updated_at, reverse=True)
        ]
        return {
            "batches": [entry for entry in entries if not project or project in entry["projects"]],
            "invalid_records": invalid,
        }

    def _save(self, batch: Batch) -> None:
        batch.updated_at = utc_now()
        self.directory.mkdir(mode=0o700, exist_ok=True)
        atomic_write_bytes(self._path(batch.batch_id), batch.model_dump_json().encode())

    def append(self, batch_id: str | None, items: list[BatchItem]) -> Batch:
        batch_id = batch_id or f"b-{uuid4().hex[:16]}"
        with self.journal.lock():
            batch = (
                self.get(batch_id) if self._path(batch_id).exists() else Batch(batch_id=batch_id)
            )
            for item in items:
                if item.spec:
                    item.spec.metadata["gpuops.batch_id"] = batch.batch_id
                    item.spec.metadata["gpuops.batch_index"] = str(len(batch.items) + 1)
                batch.items.append(item)
            self._save(batch)
            return batch

    def note(self, batch_id: str, summary: str, needs_user: bool) -> Batch:
        with self.journal.lock():
            batch = self.get(batch_id)
            batch.note = summary.strip() or None
            batch.note_at = utc_now() if batch.note else None
            batch.needs_user = needs_user and bool(batch.note)
            self._save(batch)
            return batch

    def set_error(self, batch_id: str, index: int, error: dict[str, Any]) -> None:
        with self.journal.lock():
            batch = self.get(batch_id)
            batch.items[index].error = error
            self._save(batch)

    def accepted_jobs(self, batch_id: str) -> tuple[list[JobKey], list[int]]:
        jobs: list[JobKey] = []
        skipped = []
        for index, item in enumerate(self.get(batch_id).items, 1):
            if not item.spec:
                skipped.append(index)
                continue
            entry = self.journal.get(item.run_id)
            if not entry or entry.state != JournalState.ACCEPTED:
                raise CommandError(
                    "batch_incomplete",
                    f"check gpuops batch {batch_id} --json before waiting. "
                    f"Recover submissions with gpuops batch resume {batch_id} --json",
                )
            jobs.append((entry.target, item.run_id))
        if not jobs:
            raise CommandError("batch_empty", "no valid manifests in this batch")
        return jobs, skipped

    async def inspect(
        self, batch_id: str, transport: WatchTransport, *, metrics: bool = False
    ) -> dict[str, Any]:
        batch = self.get(batch_id)
        rows: list[dict[str, Any]] = []
        requests: dict[RemoteTarget, set[str]] = {}
        destinations: dict[str, RemoteTarget] = {}
        for index, item in enumerate(batch.items, 1):
            entry = self.journal.get(item.run_id)
            row: dict[str, Any] = {
                "index": index,
                "run_id": item.run_id,
                "file": item.file,
                "submission_state": "not_submitted",
                "status": None,
            }
            if item.spec:
                row.update(
                    job_id=item.spec.id, project=item.spec.project, **experiment_fields(item.spec)
                )
            if item.error:
                row.update({k: item.error[k] for k in ("submission_state", "error_code", "error")})
            if entry:
                row["server_id"] = entry.server_id
                if entry.state == JournalState.ACCEPTED:
                    row["submission_state"] = "accepted"
                    row.pop("error", None)
                    row.pop("error_code", None)
                elif not item.error:
                    row["submission_state"] = "unknown"
                requests.setdefault(entry.target, set()).add(item.run_id)
                destinations[item.run_id] = entry.target
            rows.append(row)
        check = WatchRound(include_metrics=metrics)
        await check.collect(transport, requests)
        missing = {
            error.get("run_id")
            for error in check.errors
            if error.get("error_code") == "job_not_found"
        }
        for row in rows:
            run_id = row["run_id"]
            if run_id not in destinations:
                continue
            target = destinations[run_id]
            key = target, run_id
            observed = check.jobs_observed[key]
            # A later reconcile may have reached the server after this saved rejection.
            if row["submission_state"] == "not_accepted":
                if run_id in missing:
                    continue
                row["submission_state"] = "unknown"
                row.pop("error", None)
                row.pop("error_code", None)
            if isinstance(observed, JobRecord):
                row.pop("error", None)
                row.pop("error_code", None)
                row.update(job_outcome(target.server_id, run_id, observed))
                if key in check.observations:
                    observation = check.observations[key]
                    if metrics and "metrics" in observation:
                        row["metrics"] = observation.pop("metrics")
                    if observation:
                        row["observation"] = observation
            else:
                row["observation_error"] = observed
        flag_reused_results(rows)
        incomplete = [row["index"] for row in rows if row["submission_state"] != "accepted"]
        return {
            **batch.summary(),
            "jobs": rows,
            "counts": dict(Counter(row["status"] or row["submission_state"] for row in rows)),
            "incomplete_indices": incomplete,
            "unavailable_indices": [row["index"] for row in rows if "observation_error" in row],
            "resume_command": ["gpuops", "batch", "resume", batch.batch_id, "--json"]
            if any(batch.items[i - 1].spec for i in incomplete)
            else None,
        }
