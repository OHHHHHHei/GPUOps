from __future__ import annotations

import builtins
import fcntl
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from gpuops.config import DEFAULT_MAX_JOBS_PER_GPU
from gpuops.contracts import is_valid_run_id
from gpuops.core.capacity import ALLOCATED_STATUSES, gpu_capacity, records_on_gpu
from gpuops.core.queue_index import QueueIndex
from gpuops.core.resources import ServerResourceSnapshot
from gpuops.core.state_machine import ensure_transition
from gpuops.core.storage import StorageBudget
from gpuops.file_io import atomic_write_bytes
from gpuops.models import (
    PRIORITY_ORDER,
    Allocation,
    JobRecord,
    JobSpec,
    JobStatus,
    JobSummary,
    LaunchInfo,
    OutputDiskStatus,
    utc_now,
)


class QueueError(RuntimeError):
    pass


class JobNotFound(QueueError):
    pass


class ConcurrentUpdate(QueueError):
    pass


class ResourceConflict(QueueError):
    pass


class SubmissionConflict(QueueError):
    pass


class InvalidRunId(QueueError):
    pass


_UNSET = object()


class QueueStore:
    """Filesystem queue with one atomic JSON file per job and a derived SQLite index."""

    def __init__(self, root: str | Path, *, storage: StorageBudget | None = None):
        self.root = Path(root)
        self.storage = storage or StorageBudget(self.root)
        resolved_root = self.root.resolve()
        resolved_budget_root = self.storage.root.resolve()
        if (
            resolved_root != resolved_budget_root
            and resolved_budget_root not in resolved_root.parents
        ):
            raise ValueError("queue root must be inside the storage budget root")
        self.jobs_directory = self.root / "jobs"
        self.lock_path = self.root / "queue.lock"
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.jobs_directory.mkdir(mode=0o700, exist_ok=True)
        os.chmod(self.root, 0o700)
        os.chmod(self.jobs_directory, 0o700)
        self.lock_path.touch(mode=0o600, exist_ok=True)
        os.chmod(self.lock_path, 0o600)
        self.index = QueueIndex(self.root, self.jobs_directory, self.storage)

    @contextmanager
    def _lock(self) -> Iterator[None]:
        with self.lock_path.open("r+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _path(self, run_id: str) -> Path:
        if not is_valid_run_id(run_id):
            raise InvalidRunId(f"invalid run_id: {run_id!r}")
        return self.jobs_directory / f"{run_id}.json"

    def _read_unlocked(self, run_id: str) -> JobRecord:
        try:
            return JobRecord.model_validate_json(self._path(run_id).read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise JobNotFound(run_id) from error

    def _all_unlocked(self) -> list[JobRecord]:
        records: list[JobRecord] = []
        for path in sorted(self.jobs_directory.glob("*.json")):
            records.append(JobRecord.model_validate_json(path.read_text(encoding="utf-8")))
        return records

    def _records_for_statuses_unlocked(self, statuses: set[JobStatus]) -> list[JobRecord]:
        summaries = self.index.summaries(self._all_unlocked, statuses)
        return [self._read_unlocked(summary.run_id) for summary in summaries]

    def _write_unlocked(self, record: JobRecord) -> None:
        target = self._path(record.run_id)
        # Ordinary records stay readable after a failed upgrade restores the prior Worker.
        exclude: dict[str, Any] = {}
        if not record.console_incomplete:
            exclude["console_incomplete"] = True
        if record.output_disk_at_submission is None:
            exclude["output_disk_at_submission"] = True
        if record.spec.resources.output_disk is None:
            exclude["spec"] = {"resources": {"output_disk"}}
        payload = (record.model_dump_json(indent=2, exclude=exclude) + "\n").encode("utf-8")
        with self.storage.queue_write(len(payload)) as ensure_index_capacity:
            previous_signature = self.index.signature()
            atomic_write_bytes(target, payload, prefix=f".{record.run_id}.")
            self.index.record_written(
                record,
                previous_signature=previous_signature,
                current_signature=self.index.signature(),
                ensure_capacity=ensure_index_capacity,
            )

    def enqueue(
        self,
        spec: JobSpec,
        now: datetime | None = None,
        *,
        run_id: str | None = None,
        output_disk_at_submission: OutputDiskStatus | None = None,
    ) -> JobRecord:
        timestamp = now or utc_now()
        stable_run_id = run_id or (
            f"{spec.id}-{timestamp.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
        )
        path = self._path(stable_run_id)
        with self._lock():
            if path.exists():
                existing = self._read_unlocked(stable_run_id)
                if existing.spec == spec:
                    return existing
                raise SubmissionConflict(
                    f"run_id {stable_run_id!r} already exists with a different job spec"
                )
            record = JobRecord(
                run_id=stable_run_id,
                spec=spec,
                output_disk_at_submission=output_disk_at_submission,
                created_at=timestamp,
                updated_at=timestamp,
            )
            self._write_unlocked(record)
        return record

    def get(self, run_id: str) -> JobRecord:
        with self._lock():
            return self._read_unlocked(run_id)

    def list(self, statuses: set[JobStatus] | None = None) -> list[JobRecord]:
        with self._lock():
            records = (
                self._all_unlocked()
                if statuses is None
                else self._records_for_statuses_unlocked(statuses)
            )
        return sorted(
            records,
            key=lambda record: (
                PRIORITY_ORDER[record.spec.schedule.priority],
                record.created_at,
                record.run_id,
            ),
        )

    def count(self) -> int:
        with self._lock():
            return self.index.count(self._all_unlocked)

    def summaries(self, statuses: set[JobStatus] | None = None) -> builtins.list[JobSummary]:
        with self._lock():
            return self.index.summaries(self._all_unlocked, statuses)

    def history(
        self,
        *,
        server_id: str,
        limit: int = 50,
        project: str | None = None,
        before: tuple[datetime, str, str] | None = None,
        since: datetime | None = None,
    ) -> builtins.list[JobSummary]:
        with self._lock():
            return self.index.history(
                self._all_unlocked,
                server_id=server_id,
                limit=limit,
                project=project,
                before=before,
                since=since,
            )

    def history_projects(self) -> builtins.list[str]:
        with self._lock():
            return self.index.history_projects(self._all_unlocked)

    def terminal_after(
        self,
        after: tuple[datetime, str],
        *,
        limit: int = 50,
    ) -> builtins.list[JobSummary]:
        with self._lock():
            return self.index.terminal_after(self._all_unlocked, after, limit=limit)

    def lease(
        self,
        run_id: str,
        *,
        server_id: str,
        gpu_indices: builtins.list[int],
        worker_id: str,
        ttl: timedelta,
        expected_revision: int,
        now: datetime | None = None,
        gpu_uuids: dict[int, str] | None = None,
        samples: tuple[ServerResourceSnapshot, ServerResourceSnapshot] | None = None,
        max_jobs_per_gpu: int = DEFAULT_MAX_JOBS_PER_GPU,
    ) -> JobRecord:
        timestamp = now or utc_now()
        with self._lock():
            record = self._read_unlocked(run_id)
            if record.revision != expected_revision or record.status != JobStatus.QUEUED:
                raise ConcurrentUpdate(f"job {run_id} changed while it was being scheduled")
            request = record.spec.resources
            if request.host not in {"auto", server_id}:
                raise ResourceConflict(f"job {run_id} is pinned to {request.host}")
            if len(gpu_indices) != request.gpu_count:
                raise ResourceConflict("leased GPU count does not match the job request")
            if request.gpus is not None and sorted(gpu_indices) != request.gpus:
                raise ResourceConflict("leased GPUs do not match the job's exact request")
            requested = set(gpu_indices)
            if len(requested) != len(gpu_indices):
                raise ResourceConflict("leased GPU indices must be unique")
            active = self._records_for_statuses_unlocked(set(ALLOCATED_STATUSES))
            if samples is None:
                # Direct exclusive leases can be created without telemetry.
                if not request.exclusive:
                    raise ResourceConflict("shared leases require GPU samples")
                for index in requested:
                    holders = records_on_gpu(
                        index, (gpu_uuids or {}).get(index), active, server_id=server_id, now=None
                    )
                    if any(holders):
                        raise ResourceConflict(f"GPU {index} already has an allocation")
            else:
                for snapshot in samples:
                    cards = snapshot.by_index()
                    for index in requested:
                        gpu = cards.get(index)
                        if gpu is None or gpu.uuid != (gpu_uuids or {}).get(index):
                            raise ResourceConflict(f"GPU {index} identity changed")
                        capacity = gpu_capacity(
                            gpu,
                            active,
                            server_id=server_id,
                            now=None,
                            max_jobs_per_gpu=max_jobs_per_gpu,
                        )
                        if blocker := capacity.blocker(request):
                            raise ResourceConflict(f"GPU {index}: {blocker}")
            allocation = Allocation(
                server_id=server_id,
                gpu_indices=gpu_indices,
                gpu_uuids=gpu_uuids or {},
                worker_id=worker_id,
                lease_token=uuid.uuid4().hex,
                leased_at=timestamp,
                lease_expires_at=timestamp + ttl,
            )
            return self._transition_unlocked(
                record,
                JobStatus.LEASED,
                timestamp,
                allocation=allocation,
            )

    def transition(
        self,
        run_id: str,
        target: JobStatus,
        *,
        expected_status: JobStatus | None = None,
        expected_revision: int | None = None,
        allocation: Allocation | None | object = _UNSET,
        launch: LaunchInfo | None | object = _UNSET,
        failure_reason: str | None | object = _UNSET,
        exit_code: int | None | object = _UNSET,
        launch_error: str | None | object = _UNSET,
        console_incomplete: bool = False,
        now: datetime | None = None,
    ) -> JobRecord:
        timestamp = now or utc_now()
        with self._lock():
            record = self._read_unlocked(run_id)
            if expected_status is not None and record.status != expected_status:
                raise ConcurrentUpdate(f"expected {expected_status}, found {record.status}")
            if expected_revision is not None and record.revision != expected_revision:
                raise ConcurrentUpdate(
                    f"expected revision {expected_revision}, found {record.revision}"
                )
            return self._transition_unlocked(
                record,
                target,
                timestamp,
                allocation=allocation,
                launch=launch,
                failure_reason=failure_reason,
                exit_code=exit_code,
                launch_error=launch_error,
                console_incomplete=console_incomplete,
            )

    def request_cancel(
        self,
        run_id: str,
        *,
        reason: str | None = None,
        now: datetime | None = None,
    ) -> JobRecord:
        """Persist an idempotent cancellation request under the queue lock."""

        if reason is not None and (not reason.strip() or len(reason) > 500):
            raise ValueError("cancel reason must contain 1 to 500 characters")
        timestamp = now or utc_now()
        with self._lock():
            record = self._read_unlocked(run_id)
            if record.status.terminal or record.status == JobStatus.CANCEL_REQUESTED:
                return record
            # The request and the state transition share one durable write. The
            # Worker may confirm process exit much later than this first request.
            record = record.model_copy(
                update={"cancel_requested_at": timestamp, "cancel_reason": reason}
            )
            target = (
                JobStatus.CANCELLED
                if record.status in {JobStatus.QUEUED, JobStatus.LEASED}
                else JobStatus.CANCEL_REQUESTED
            )
            return self._transition_unlocked(record, target, timestamp)

    def _transition_unlocked(
        self,
        record: JobRecord,
        target: JobStatus,
        timestamp: datetime,
        *,
        allocation: Allocation | None | object = _UNSET,
        launch: LaunchInfo | None | object = _UNSET,
        failure_reason: str | None | object = _UNSET,
        exit_code: int | None | object = _UNSET,
        launch_error: str | None | object = _UNSET,
        console_incomplete: bool = False,
    ) -> JobRecord:
        ensure_transition(record.status, target)
        updates: dict[str, Any] = {
            "status": target,
            "revision": record.revision + 1,
            "updated_at": timestamp,
        }
        if allocation is not _UNSET:
            updates["allocation"] = allocation
        if launch is not _UNSET:
            updates["launch"] = launch
        if failure_reason is not _UNSET:
            updates["failure_reason"] = failure_reason
        if exit_code is not _UNSET:
            updates["exit_code"] = exit_code
        if launch_error is not _UNSET:
            updates["launch_error"] = launch_error
        if console_incomplete:
            updates["console_incomplete"] = True
        if target.terminal:
            updates["finished_at"] = timestamp
        updated = JobRecord.model_validate(record.model_copy(update=updates).model_dump())
        self._write_unlocked(updated)
        return updated

    def release_expired_leases(self, now: datetime | None = None) -> builtins.list[JobRecord]:
        timestamp = now or utc_now()
        released: list[JobRecord] = []
        with self._lock():
            for record in self._records_for_statuses_unlocked({JobStatus.LEASED}):
                if (
                    record.status == JobStatus.LEASED
                    and record.allocation is not None
                    and record.allocation.lease_expires_at <= timestamp
                ):
                    released.append(
                        self._transition_unlocked(
                            record,
                            JobStatus.QUEUED,
                            timestamp,
                            allocation=None,
                        )
                    )
        return released
