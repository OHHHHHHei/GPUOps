"""Fixed JSON RPC boundary for host-local GPUOps worker operations."""

from __future__ import annotations

import builtins
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from gpuops import __version__
from gpuops.compute import PREFIX as COMPUTE_PREFIX
from gpuops.compute import job_compute
from gpuops.config import SchedulerSettings
from gpuops.contracts import is_valid_run_id
from gpuops.core.capacity import ALLOCATED_STATUSES
from gpuops.core.holds import HoldConflict, HoldRequest, HoldStore, ReleaseRequest
from gpuops.core.output_disk import OutputDisks
from gpuops.core.queue import (
    InvalidRunId,
    JobNotFound,
    QueueStore,
    SubmissionConflict,
)
from gpuops.core.queue_wait import queue_wait
from gpuops.core.resources import ResourceProbe
from gpuops.core.storage import StorageBudget, StorageQuotaExceeded
from gpuops.history import HistoryKey, RecapItem, RecapPage, decode_cursor, encode_cursor
from gpuops.models import (
    ACTIVE_JOB_STATUSES,
    JobRecord,
    JobSpec,
    JobStatus,
    JobSummary,
    experiment_fields,
    utc_now,
    validate_new_submission,
)
from gpuops.progress import PREFIX, job_progress
from gpuops.version import release_mismatch_message
from gpuops.worker.accounting import supervisor_exit
from gpuops.worker.app import (
    LOG_BUDGET_BYTES,
    STATE_BUDGET_BYTES,
    WorkerReadiness,
    worker_readiness,
)
from gpuops.worker.explanations import explain_job
from gpuops.worker.failure import failure_hint
from gpuops.worker.memory import memory_peaks
from gpuops.worker.observation import observe_jobs
from gpuops.worker.runtime import RuntimePaths, WorkerProcessStatus, inspect_worker
from gpuops.worker.sampling import CachedGpuProbe

RPC_API_VERSION = "gpuops.worker.rpc/v1"
MAX_WATCH_JOBS = 500
# Each page starts a remote interpreter. Bound the response while amortizing SSH.
RECAP_PAGE_SIZE = 1024
DEFAULT_TOTAL_BUDGET_BYTES = STATE_BUDGET_BYTES
DEFAULT_LOG_BUDGET_BYTES = LOG_BUDGET_BYTES
DEFAULT_LOG_TAIL_BYTES = 64 * 1024
DEFAULT_MAX_LOG_TAIL_BYTES = 1024 * 1024
# Leaves room for tracebacks after the last report. The open Web detail polls this.
PROGRESS_TAIL_BYTES = 1024 * 1024
PROGRESS_MARKER = PREFIX.encode()
COMPUTE_MARKER = COMPUTE_PREFIX.encode()


def _report_lines(content: bytes, marker: bytes) -> list[str]:
    if marker not in content:
        return []
    return [
        line.decode("utf-8", errors="replace") for line in content.splitlines() if marker in line
    ]


class WorkerRpcError(RuntimeError):
    code = "rpc_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details


class InvalidEnvelope(WorkerRpcError):
    code = "invalid_envelope"


class VersionMismatch(WorkerRpcError):
    code = "version_mismatch"


class InvalidParams(WorkerRpcError):
    code = "invalid_params"


class UnsupportedMethod(WorkerRpcError):
    code = "method_not_found"


class HostMismatch(WorkerRpcError):
    code = "host_mismatch"


class RunIdConflict(WorkerRpcError):
    code = "run_id_conflict"


class GpuHoldConflict(WorkerRpcError):
    code = "hold_conflict"


class RpcJobNotFound(WorkerRpcError):
    code = "job_not_found"


class LogNotFound(WorkerRpcError):
    code = "log_not_found"


class InternalRpcError(WorkerRpcError):
    code = "internal_error"


class WorkerUnavailable(WorkerRpcError):
    code = "worker_unavailable"


def _heartbeat_health(
    status: WorkerProcessStatus, readiness: WorkerReadiness
) -> dict[str, Any] | None:
    if not readiness.fresh_heartbeat or status.heartbeat is None:
        return None
    return status.heartbeat.get("job_health")


def _history_filters(params: Mapping[str, Any]) -> tuple[str | None, HistoryKey | None]:
    project = params.get("project")
    if project is not None and (not isinstance(project, str) or not project):
        raise InvalidParams("project must be a non-empty string")
    try:
        before = decode_cursor(params.get("cursor"))
    except ValueError as error:
        raise InvalidParams(str(error)) from error
    return project, before


class WorkerRpc:
    """Parse and dispatch a deliberately small, versioned JSON request surface."""

    _METHODS = frozenset(
        {
            "submit",
            "list",
            "show",
            "logs",
            "health",
            "cancel",
            "history",
            "watch",
            "recap",
            "gpu_hold",
            "release_gpu_hold",
        }
    )

    def __init__(
        self,
        state_root: str | Path,
        *,
        server_id: str,
        queue: QueueStore | None = None,
        storage: StorageBudget | None = None,
        total_budget_bytes: int = DEFAULT_TOTAL_BUDGET_BYTES,
        log_budget_bytes: int = DEFAULT_LOG_BUDGET_BYTES,
        max_log_tail_bytes: int = DEFAULT_MAX_LOG_TAIL_BYTES,
        worker_inspector: Callable[[RuntimePaths], WorkerProcessStatus] = inspect_worker,
        clock: Callable[[], datetime] = utc_now,
        readiness_probe: Callable[[], tuple[bool, str]] | None = None,
        resource_probe: ResourceProbe | None = None,
        max_snapshot_age_seconds: float | None = None,
    ) -> None:
        if not server_id.strip():
            raise ValueError("server_id cannot be empty")
        if max_log_tail_bytes <= 0:
            raise ValueError("max_log_tail_bytes must be positive")
        snapshot_age = (
            SchedulerSettings().max_snapshot_age_seconds
            if max_snapshot_age_seconds is None
            else max_snapshot_age_seconds
        )
        if snapshot_age <= 0:
            raise ValueError("max_snapshot_age_seconds must be positive")

        self.state_root = Path(state_root).expanduser()
        self.state_root.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(self.state_root, 0o700)
        self.server_id = server_id
        self.worker_inspector = worker_inspector
        self.clock = clock
        self.readiness_probe = readiness_probe
        self.resource_probe = (
            resource_probe
            if resource_probe is not None
            else CachedGpuProbe(self.state_root, server_id, clock=clock)
        )
        self.max_snapshot_age_seconds = snapshot_age
        self.storage = storage or StorageBudget(
            self.state_root,
            total_budget_bytes=total_budget_bytes,
            log_budget_bytes=log_budget_bytes,
        )
        if self.storage.root.resolve() != self.state_root.resolve():
            raise ValueError("storage budget must use the worker state root")

        self.queue_directory = self.state_root / "queue"
        self.runs_directory = self.state_root / "runs"
        self.logs_directory = self.storage.logs_directory
        self.runs_directory.mkdir(mode=0o700, exist_ok=True)
        os.chmod(self.runs_directory, 0o700)
        self.queue = queue or QueueStore(self.queue_directory, storage=self.storage)
        if self.queue.root.resolve() != self.queue_directory.resolve():
            raise ValueError("queue must use state_root/queue")
        self.max_log_tail_bytes = max_log_tail_bytes

    def handle_json(self, payload: str | bytes) -> dict[str, Any]:
        try:
            request = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            message = getattr(error, "msg", str(error))
            return self._error_response(InvalidEnvelope(f"invalid JSON: {message}"), None)
        return self.handle(request)

    def handle(self, request: Any) -> dict[str, Any]:
        request_id: str | None = None
        try:
            if isinstance(request, dict):
                value = request.get("request_id")
                if value is not None:
                    if not isinstance(value, str) or not 1 <= len(value) <= 128:
                        raise InvalidEnvelope("request_id must be a string of 1 to 128 characters")
                    request_id = value
            envelope = self._parse_envelope(request)
            method = envelope["method"]
            params = envelope["params"]
            result = getattr(self, method)(params)
            return self._success_response(result, request_id)
        except WorkerRpcError as error:
            return self._error_response(error, request_id)
        except HoldConflict as error:
            return self._error_response(GpuHoldConflict(str(error)), request_id)
        except ValidationError as error:
            details = {
                "errors": [
                    {
                        "location": [str(part) for part in item["loc"]],
                        "message": item["msg"],
                        "type": item["type"],
                    }
                    for item in error.errors()
                ]
            }
            return self._error_response(
                InvalidParams("job_spec validation failed", details=details),
                request_id,
            )
        except InvalidRunId as error:
            return self._error_response(InvalidParams(str(error)), request_id)
        except StorageQuotaExceeded as error:
            quota_error = WorkerRpcError(str(error))
            quota_error.code = "storage_quota_exceeded"
            return self._error_response(quota_error, request_id)
        except Exception:
            return self._error_response(
                InternalRpcError("worker RPC failed unexpectedly"),
                request_id,
            )

    def gpu_hold(self, params: Mapping[str, Any]) -> dict[str, Any]:
        try:
            request = HoldRequest.model_validate(params)
        except ValidationError as error:
            raise InvalidParams("占卡请求无效，显存应为正整数 MiB，时长为 1 到 30 分钟") from error
        if request.server_id != self.server_id:
            raise HostMismatch("占卡请求的服务器不匹配")
        readiness = self._inspect_readiness()
        if not readiness.ready:
            raise WorkerUnavailable(readiness.reason)
        sample = self.resource_probe.snapshot()
        now = self.clock()
        gpu = sample.by_index().get(request.gpu_index)
        if not sample.is_usable(self.server_id, self.max_snapshot_age_seconds, now) or gpu is None:
            raise HoldConflict("无法获取最新 GPU 状态，请稍后重试")
        if (
            gpu.sampled_at
            and not 0 <= (now - gpu.sampled_at).total_seconds() <= self.max_snapshot_age_seconds
        ):
            raise HoldConflict("GPU 采样已过期，请刷新后重试")
        jobs = self.queue.list(set(ALLOCATED_STATUSES))
        hold = HoldStore(self.state_root).create(request, gpu, jobs, now)
        return {"hold": hold.model_dump(mode="json", exclude_none=True)}

    def release_gpu_hold(self, params: Mapping[str, Any]) -> dict[str, Any]:
        try:
            request = ReleaseRequest.model_validate(params)
        except ValidationError as error:
            raise InvalidParams("释放请求无效") from error
        if request.server_id != self.server_id:
            raise HostMismatch("释放请求的服务器不匹配")
        hold = HoldStore(self.state_root).release(request)
        return {"hold": hold.model_dump(mode="json", exclude_none=True) if hold else None}

    def submit(self, params: Mapping[str, Any]) -> dict[str, Any]:
        self._validate_param_keys(params, required={"run_id", "job_spec"})
        run_id = self._require_run_id(params["run_id"])
        job_spec = JobSpec.model_validate(params["job_spec"])
        if job_spec.resources.host != self.server_id:
            raise HostMismatch(
                f"job host {job_spec.resources.host!r} does not match {self.server_id!r}"
            )
        try:
            existing = self.queue.get(run_id)
        except JobNotFound:
            pass
        else:
            if existing.spec != job_spec:
                raise RunIdConflict(f"run_id {run_id!r} already exists with a different job spec")
            return {"durable": True, "job": existing.model_dump(mode="json")}
        try:
            validate_new_submission(job_spec)
        except ValueError as error:
            raise InvalidParams(str(error)) from error
        readiness = self._inspect_readiness()
        if readiness.error_code == VersionMismatch.code:
            raise VersionMismatch(readiness.reason)
        if not readiness.ready:
            raise WorkerUnavailable(f"background worker is unavailable: {readiness.reason}")
        # Keep a durable receipt even when the job must wait for output space.
        disk = job_spec.resources.output_disk
        check = None
        if disk is not None:
            check = OutputDisks(self.queue.list(set(ALLOCATED_STATUSES))).check(disk)
        try:
            record = self.queue.enqueue(job_spec, run_id=run_id, output_disk_at_submission=check)
        except SubmissionConflict as error:
            raise RunIdConflict(str(error)) from error
        return {"durable": True, "job": record.model_dump(mode="json")}

    def list(self, params: Mapping[str, Any]) -> dict[str, Any]:
        self._validate_param_keys(params, required=set(), optional={"statuses", "summary"})
        statuses_value = params.get("statuses")
        statuses: set[JobStatus] | None = None
        if statuses_value is not None:
            if not isinstance(statuses_value, list) or not statuses_value:
                raise InvalidParams("statuses must be a non-empty JSON array")
            try:
                statuses = {JobStatus(value) for value in statuses_value}
            except (TypeError, ValueError) as error:
                raise InvalidParams("statuses contains an unknown job status") from error
        summary = params.get("summary", False)
        if not isinstance(summary, bool):
            raise InvalidParams("summary must be a boolean")
        if summary:
            jobs = self.queue.summaries(statuses)
            return {"jobs": [job.model_dump(mode="json") for job in jobs], "count": len(jobs)}
        records = self.queue.list(statuses)
        return {
            "jobs": [record.model_dump(mode="json") for record in records],
            "count": len(records),
        }

    def history(self, params: Mapping[str, Any]) -> dict[str, Any]:
        self._validate_param_keys(params, required=set(), optional={"limit", "project", "cursor"})
        limit = params.get("limit", 50)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 101:
            raise InvalidParams("limit must be an integer between 1 and 101")
        project, before = _history_filters(params)
        jobs = self.queue.history(
            server_id=self.server_id, limit=limit, project=project, before=before
        )
        return {
            "jobs": [job.model_dump(mode="json") for job in jobs],
            "projects": self.queue.history_projects(),
        }

    def recap(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Fetch active jobs once and a page of recent outcomes in one read-only RPC."""
        self._validate_param_keys(
            params, required={"since"}, optional={"project", "cursor", "summary"}
        )
        summary_only = params.get("summary", False)
        if not isinstance(summary_only, bool):
            raise InvalidParams("summary must be a boolean")
        project, before = _history_filters(params)
        try:
            since = datetime.fromisoformat(params["since"])
            if since.tzinfo is None:
                raise ValueError
        except (TypeError, ValueError) as error:
            raise InvalidParams("since must be a timestamp with a time zone") from error

        errors = []
        summaries = {}
        if before is None:
            try:
                for job in self.queue.summaries(ACTIVE_JOB_STATUSES):
                    if not project or job.project == project:
                        summaries[job.run_id] = job
            except (OSError, ValueError, RuntimeError) as error:
                errors.append({"scope": "queue", "error": str(error)})
        cursor = None
        try:
            recent = self.queue.history(
                server_id=self.server_id,
                project=project,
                before=before,
                since=since,
                limit=RECAP_PAGE_SIZE + 1,
            )
            for job in recent[:RECAP_PAGE_SIZE]:
                summaries[job.run_id] = job
            if len(recent) > RECAP_PAGE_SIZE:
                last = recent[RECAP_PAGE_SIZE - 1]
                assert last.finished_at
                cursor = encode_cursor((last.finished_at, last.run_id, self.server_id))
        except (OSError, ValueError, RuntimeError) as error:
            errors.append({"scope": "history", "error": str(error)})

        # The index uses queue time. An earlier supervisor exit can fall outside the window.
        items = [
            item
            for item in self._recap_items(summaries, errors, summary_only=summary_only)
            if item.summary.finished_at is None or item.summary.finished_at >= since
        ]
        return RecapPage(jobs=items, errors=errors, next_cursor=cursor).model_dump(
            mode="json", exclude_defaults=summary_only
        )

    def _recap_items(
        self,
        summaries: dict[str, JobSummary],
        errors: builtins.list[dict[str, str]],
        *,
        summary_only: bool,
    ) -> builtins.list[RecapItem]:
        items = []
        records = []
        for run_id, summary in summaries.items():
            try:
                record = self._get_job(run_id)
            except (RpcJobNotFound, OSError, ValueError) as error:
                items.append(RecapItem(summary=summary, observation_error=str(error)))
                errors.append({"scope": "job", "run_id": run_id, "error": str(error)})
                continue
            records.append(record)
            current = JobSummary.from_record(record)
            details = experiment_fields(record.spec)
            if summary_only:
                details = {k: v for k, v in details.items() if k in ("workload", "batch_id")}
            else:
                details.update(record.cancellation_fields())
            if exited := supervisor_exit(record, self.runs_directory, self.clock()):
                if record.status.terminal:
                    current.finished_at = exited
                else:
                    # Stop the accounting clock without predicting the final queue outcome.
                    details["supervisor_exited_at"] = exited.isoformat()
            items.append(
                RecapItem(
                    summary=current,
                    details=details,
                    queue_wait=None if summary_only else queue_wait(self.queue.root, record),
                    exit_code=record.exit_code,
                    console_incomplete=record.console_incomplete,
                )
            )
        if records:
            try:
                status = self.worker_inspector(RuntimePaths.from_state_directory(self.state_root))
                readiness = worker_readiness(status, server_id=self.server_id, now=self.clock())
                if readiness.error_code == "version_mismatch":
                    errors.append(
                        {
                            "scope": "worker",
                            "error": readiness.reason,
                            "error_code": readiness.error_code,
                        }
                    )
                elif not readiness.ready and any(
                    "supervisor_exited_at" in i.details for i in items
                ):
                    errors.append(
                        {
                            "scope": "worker",
                            "error_code": "pending_reconciliation",
                            "error": "Worker unavailable with unreconciled job exits",
                        }
                    )
                if not summary_only:
                    health = _heartbeat_health(status, readiness)
                    observations = observe_jobs(
                        records, health, self.runs_directory, batch_paths=True
                    )
                    for item in items:
                        item.observation = observations.get(item.summary.run_id)
            except (OSError, ValueError, RuntimeError) as error:
                errors.append({"scope": "watch", "error": str(error)})
                for item in items:
                    item.observation_error = item.observation_error or str(error)
        return items

    def show(self, params: Mapping[str, Any]) -> dict[str, Any]:
        self._validate_param_keys(params, required={"run_id"}, optional={"explain"})
        explain = params.get("explain", False)
        if not isinstance(explain, bool):
            raise InvalidParams("explain must be a boolean")
        record = self._get_job(params["run_id"])
        result = {"job": record.model_dump(mode="json")}
        if explain:
            result["explanation"] = explain_job(
                record,
                server_id=self.server_id,
                queue=self.queue,
                resource_probe=self.resource_probe,
                readiness_probe=self._worker_readiness,
                clock=self.clock,
                max_snapshot_age_seconds=self.max_snapshot_age_seconds,
                disk_free_bytes=self._disk_free_bytes(),
            )
            health = self._job_health() if record.status == JobStatus.RUNNING else None
            observation = observe_jobs([record], health, self.runs_directory).get(record.run_id)
            details = result["explanation"]["details"]
            if observation:
                details["observation"] = observation
            tail = self._console_tail(record)
            if progress := self._job_progress(record, tail):
                details["progress"] = progress
            if compute := self._job_compute(record, tail):
                details["compute"] = compute
            if record.status == JobStatus.FAILED:
                hint = failure_hint(record, tail)
                details["failure"] = {"category": hint.category, "evidence": hint.evidence}
                result["explanation"]["next_action"] = hint.next_action
            if waiting := queue_wait(self.queue.root, record):
                details["queue_wait"] = waiting
            if record.launch and (peaks := memory_peaks(self.runs_directory, record, self.clock())):
                details["memory_peaks"] = peaks
        return result

    def cancel(self, params: Mapping[str, Any]) -> dict[str, Any]:
        self._validate_param_keys(params, required={"run_id"}, optional={"reason"})
        run_id = self._require_run_id(params["run_id"])
        reason = params.get("reason")
        if reason is not None and (not isinstance(reason, str) or not reason.strip()):
            raise InvalidParams("reason must be a non-empty string")
        if isinstance(reason, str) and len(reason) > 500:
            raise InvalidParams("reason cannot exceed 500 characters")
        try:
            record = self.queue.request_cancel(run_id, reason=reason)
        except JobNotFound as error:
            raise RpcJobNotFound(f"job {run_id!r} does not exist") from error
        return {"durable": True, "job": record.model_dump(mode="json")}

    def logs(self, params: Mapping[str, Any]) -> dict[str, Any]:
        self._validate_param_keys(params, required={"run_id"}, optional={"tail_bytes"})
        run_id = self._require_run_id(params["run_id"])
        record = self._get_job(run_id)
        tail_bytes = params.get(
            "tail_bytes",
            min(DEFAULT_LOG_TAIL_BYTES, self.max_log_tail_bytes),
        )
        if isinstance(tail_bytes, bool) or not isinstance(tail_bytes, int):
            raise InvalidParams("tail_bytes must be an integer")
        if not 1 <= tail_bytes <= self.max_log_tail_bytes:
            raise InvalidParams(f"tail_bytes must be between 1 and {self.max_log_tail_bytes}")

        content, names, modified_at, truncated = self._read_console(run_id, tail_bytes)
        sampled_at = time.time()
        utc_offset = datetime.now().astimezone().utcoffset()
        assert utc_offset is not None
        return {
            "run_id": run_id,
            "content": content.decode("utf-8", errors="replace"),
            "returned_bytes": len(content),
            "truncated": truncated,
            "console_incomplete": record.console_incomplete,
            "files": list(reversed(names)),
            "source": str(self.logs_directory / run_id / names[0]) if names else None,
            "modified_at": modified_at,
            "sampled_at": sampled_at,
            "utc_offset_seconds": utc_offset.total_seconds(),
        }

    def _read_console(
        self, run_id: str, tail_bytes: int
    ) -> tuple[bytes, builtins.list[str], float | None, bool]:
        """Read the end of the rotated console files, naming the newest file first."""

        run_directory = self.logs_directory / run_id
        expected_directory = run_directory.resolve(strict=False)
        if self.logs_directory.resolve() not in expected_directory.parents:
            raise InvalidParams("run_id escapes the log directory")
        if run_directory.is_symlink() or not run_directory.is_dir():
            raise LogNotFound(f"no console log exists for {run_id!r}")

        candidates = []
        # Rotation numbers define the stream order even when several files
        # were written within the same filesystem clock tick.
        for path in run_directory.glob("console.log*"):
            match = re.fullmatch(r"console\.log(?:\.([1-9][0-9]*))?", path.name)
            if not match or path.is_symlink() or not path.is_file():
                continue
            try:
                if path.resolve().parent != expected_directory:
                    continue
                metadata = path.stat()
            except FileNotFoundError:
                continue
            candidates.append((int(match[1] or 0), path.name, path, metadata.st_size))
        candidates.sort()
        if not candidates:
            raise LogNotFound(f"no console log exists for {run_id!r}")

        remaining = tail_bytes
        chunks: list[bytes] = []
        selected_names: list[str] = []
        modified_at: float | None = None
        total_bytes = sum(item[3] for item in candidates)
        for _, name, path, size in candidates:
            if remaining == 0:
                break
            try:
                with path.open("rb") as handle:
                    modified = os.fstat(handle.fileno()).st_mtime
                    read_bytes = min(size, remaining)
                    handle.seek(-read_bytes, os.SEEK_END)
                    chunk = handle.read(read_bytes)
                    if chunk:
                        modified_at = (
                            max(modified_at, modified) if modified_at is not None else modified
                        )
                        chunks.append(chunk)
                        selected_names.append(name)
                        remaining -= len(chunk)
            except FileNotFoundError:
                continue
        content = b"".join(reversed(chunks))
        if not content and total_bytes:
            raise LogNotFound(f"console logs for {run_id!r} changed while being read")
        return content, selected_names, modified_at, total_bytes > len(content)

    def _console_tail(self, record: JobRecord) -> bytes:
        if record.launch is None:
            return b""
        try:
            return self._read_console(record.run_id, PROGRESS_TAIL_BYTES)[0]
        except (WorkerRpcError, OSError):
            return b""

    def _job_progress(self, record: JobRecord, content: bytes) -> dict[str, Any] | None:
        if record.launch is None or not content:
            return None
        return job_progress(
            _report_lines(content, PROGRESS_MARKER),
            started_at=record.launch.started_at.timestamp(),
            now=(record.finished_at or self.clock()).timestamp(),
            running=record.status == JobStatus.RUNNING,
        )

    def _job_compute(self, record: JobRecord, content: bytes) -> dict[str, Any] | None:
        if record.launch is None or record.allocation is None:
            return None
        lines = _report_lines(content, COMPUTE_MARKER)
        if not lines:
            return None
        probe = self.resource_probe
        return job_compute(
            lines,
            started_at=record.launch.started_at.timestamp(),
            now=(record.finished_at or self.clock()).timestamp(),
            gpu_uuids=list(record.allocation.gpu_uuids.values()),
            gpu_count=len(record.allocation.gpu_indices),
            gpu_models=probe.gpu_models() if isinstance(probe, CachedGpuProbe) else {},
            allows_sharing=not record.spec.resources.exclusive,
        )

    def _disk_free_bytes(self) -> int | None:
        try:
            return shutil.disk_usage(self.state_root).free
        except OSError:
            return None

    def _job_health(self) -> dict[str, Any] | None:
        status = self.worker_inspector(RuntimePaths.from_state_directory(self.state_root))
        readiness = worker_readiness(status, server_id=self.server_id, now=self.clock())
        return _heartbeat_health(status, readiness)

    def watch(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Read process health and selected records without sampling or storage scans."""

        self._validate_param_keys(params, required={"run_ids"})
        values = params["run_ids"]
        if not isinstance(values, list) or len(values) > MAX_WATCH_JOBS:
            raise InvalidParams(f"run_ids must be a list of at most {MAX_WATCH_JOBS} IDs")
        run_ids = list(dict.fromkeys(self._require_run_id(value) for value in values))
        status = self.worker_inspector(RuntimePaths.from_state_directory(self.state_root))
        readiness = worker_readiness(status, server_id=self.server_id, now=self.clock())
        heartbeat = status.heartbeat or {}
        jobs: dict[str, Any] = {}
        records: list[JobRecord] = []
        for run_id in run_ids:
            try:
                record = self._get_job(run_id)
                records.append(record)
                jobs[run_id] = record.model_dump(mode="json")
            except RpcJobNotFound:
                jobs[run_id] = None
            except (OSError, ValueError) as error:
                jobs[run_id] = {"error": {"code": "job_read_failed", "message": str(error)}}
        return {
            "server_id": self.server_id,
            "worker": {
                "process": status.state.value,
                "ready": readiness.ready,
                "reason": readiness.reason,
                "release": readiness.release,
                "error_code": readiness.error_code,
                "heartbeat_at": heartbeat.get("heartbeat_at"),
                "last_tick_error": heartbeat.get("last_tick_error"),
                "disk_free_bytes": self._disk_free_bytes(),
                # A degraded tick can still carry a current output disk sample.
                "output_disks": heartbeat.get("output_disks")
                if readiness.fresh_heartbeat
                else None,
            },
            "jobs": jobs,
            "observations": observe_jobs(
                records, _heartbeat_health(status, readiness), self.runs_directory
            ),
        }

    def health(self, params: Mapping[str, Any]) -> dict[str, Any]:
        self._validate_param_keys(params, required=set())
        job_count = self.queue.count()
        usage = self.storage.usage()
        readiness = self._inspect_readiness()
        return {
            "status": "ok" if readiness.ready else "unavailable",
            "server_id": self.server_id,
            "release": __version__,
            "durable": readiness.ready,
            "worker": {
                "ready": readiness.ready,
                "reason": readiness.reason,
                "release": readiness.release,
                "error_code": readiness.error_code,
            },
            "queue": {"jobs": job_count},
            "storage": {
                "disk_free_bytes": self._disk_free_bytes(),
                "total_bytes": usage.total_bytes,
                "log_bytes": usage.log_bytes,
                "total_budget_bytes": self.storage.total_budget_bytes,
                "log_budget_bytes": self.storage.log_budget_bytes,
            },
            "paths": {"queue": "queue", "runs": "runs", "logs": "logs"},
        }

    def _worker_readiness(self) -> tuple[bool, str]:
        readiness = self._inspect_readiness()
        return readiness.ready, readiness.reason

    def _inspect_readiness(self) -> WorkerReadiness:
        if self.readiness_probe is not None:
            ready, reason = self.readiness_probe()
            return WorkerReadiness(ready, reason, __version__ if ready else None)
        paths = RuntimePaths.from_state_directory(self.state_root)
        return worker_readiness(
            self.worker_inspector(paths),
            server_id=self.server_id,
            now=self.clock(),
        )

    def _get_job(self, run_id_value: Any) -> JobRecord:
        run_id = self._require_run_id(run_id_value)
        try:
            return self.queue.get(run_id)
        except JobNotFound as error:
            raise RpcJobNotFound(f"job {run_id!r} does not exist") from error

    def _parse_envelope(self, request: Any) -> dict[str, Any]:
        if not isinstance(request, dict):
            raise InvalidEnvelope("request must be a JSON object")
        allowed = {"api_version", "release", "method", "params", "request_id"}
        unexpected = set(request).difference(allowed)
        if unexpected:
            raise InvalidEnvelope(f"unexpected envelope fields: {', '.join(sorted(unexpected))}")
        if request.get("api_version") != RPC_API_VERSION:
            raise InvalidEnvelope(f"api_version must be {RPC_API_VERSION!r}")
        release = request.get("release")
        if "release" in request and (not isinstance(release, str) or not release):
            raise InvalidEnvelope("release must be a non-empty string")
        method = request.get("method")
        # In-flight waits keep using the unchanged read-only watch schema.
        compatible_watch = (
            method == "watch"
            and release in ("0.7.3", "0.7.4", "0.7.5", "0.7.6")
            and __version__ == "0.7.7"
        )
        if release != __version__ and not compatible_watch:
            raise VersionMismatch(release_mismatch_message(release, __version__, self.server_id))
        if not isinstance(method, str) or method not in self._METHODS:
            raise UnsupportedMethod(f"unsupported worker RPC method: {method!r}")
        params = request.get("params", {})
        if not isinstance(params, dict):
            raise InvalidEnvelope("params must be a JSON object")
        return {"method": method, "params": params}

    @staticmethod
    def _validate_param_keys(
        params: Mapping[str, Any],
        *,
        required: set[str],
        optional: set[str] | None = None,
    ) -> None:
        optional = optional or set()
        missing = required.difference(params)
        unexpected = set(params).difference(required | optional)
        if missing:
            raise InvalidParams(f"missing parameters: {', '.join(sorted(missing))}")
        if unexpected:
            raise InvalidParams(f"unexpected parameters: {', '.join(sorted(unexpected))}")

    @staticmethod
    def _require_run_id(value: Any) -> str:
        if not isinstance(value, str) or not is_valid_run_id(value):
            raise InvalidParams("run_id is invalid")
        return value

    @staticmethod
    def _success_response(result: dict[str, Any], request_id: str | None) -> dict[str, Any]:
        response: dict[str, Any] = {
            "api_version": RPC_API_VERSION,
            "ok": True,
            "result": result,
        }
        if request_id is not None:
            response["request_id"] = request_id
        return response

    @staticmethod
    def _error_response(error: WorkerRpcError, request_id: str | None) -> dict[str, Any]:
        error_payload: dict[str, Any] = {"code": error.code, "message": str(error)}
        if error.details is not None:
            error_payload["details"] = error.details
        response: dict[str, Any] = {
            "api_version": RPC_API_VERSION,
            "ok": False,
            "error": error_payload,
        }
        if request_id is not None:
            response["request_id"] = request_id
        return response
