"""Small per-run snapshots, independent of the queue and the training pipe."""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from gpuops.compute import PREFIX as COMPUTE_PREFIX
from gpuops.compute import job_compute, restore_peaks
from gpuops.core.queue import QueueStore
from gpuops.file_io import LOW_DISK_BYTES, atomic_write_bytes
from gpuops.history import RecapCompute
from gpuops.models import JobRecord, JobStatus
from gpuops.progress import PREFIX, job_progress
from gpuops.worker.accounting import supervisor_exit
from gpuops.worker.console import read_console
from gpuops.worker.memory import memory_peaks
from gpuops.worker.supervisor import CONSOLE_BACKUPS, CONSOLE_MAX_BYTES

RETAINED_BYTES = CONSOLE_MAX_BYTES * (1 + CONSOLE_BACKUPS)
PROGRESS_MARKER = PREFIX.encode()
COMPUTE_MARKER = COMPUTE_PREFIX.encode()
BACKFILL_PAGE_SIZE = 128
BACKFILL_SECONDS = 0.1
logger = logging.getLogger(__name__)


def _report_lines(content: bytes, marker: bytes) -> list[str]:
    if marker not in content:
        return []
    return [
        line.decode("utf-8", errors="replace") for line in content.splitlines() if marker in line
    ]


def reports(
    job: JobRecord,
    content: bytes,
    names: list[str],
    truncated: bool,
    now: datetime,
    gpu_models: Callable[[], dict[str, str]],
) -> dict[str, Any]:
    if job.launch is None:
        return {}
    start = job.launch.started_at.timestamp()
    end = (job.finished_at or now).timestamp()
    progress = job_progress(
        _report_lines(content, PROGRESS_MARKER),
        started_at=start,
        now=end,
        running=job.status == JobStatus.RUNNING,
    )
    result: dict[str, Any] = {}
    if progress:
        result["progress"] = progress
    incomplete = truncated or job.console_incomplete or f"console.log.{CONSOLE_BACKUPS}" in names
    lines = _report_lines(content, COMPUTE_MARKER)
    if lines and job.allocation:
        compute = job_compute(
            lines,
            started_at=start,
            now=end,
            gpu_uuids=list(job.allocation.gpu_uuids.values()),
            gpu_count=len(job.allocation.gpu_indices),
            gpu_models=gpu_models(),
            allows_sharing=not job.spec.resources.exclusive,
            possibly_incomplete=incomplete,
        )
        if compute:
            result["compute"] = compute
    if incomplete and "compute" not in result:
        result["report_status"] = "partial"
    return result


def save_reports(
    job: JobRecord,
    runs: Path,
    logs: Path,
    gpu_models: Callable[[], dict[str, str]],
    *,
    historical: bool = False,
) -> None:
    """Read the retained console once after exit. Never store raw output."""
    if not (job.status.terminal and job.launch and job.finished_at):
        return
    try:
        content, names, _, truncated = read_console(logs, job.run_id, RETAINED_BYTES)
    except FileNotFoundError:
        return
    if historical and "console.log.1" in names:
        # An older rotation may already have been reclaimed.
        truncated = True
    data = reports(job, content, names, truncated, job.finished_at, gpu_models)
    if not data:
        data["report_status"] = "none"
    data["started_at"] = job.launch.started_at.isoformat()
    if historical:
        (runs / job.run_id).mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic_write_bytes(
        runs / job.run_id / "metrics.json",
        json.dumps(data, separators=(",", ":"), allow_nan=False).encode(),
    )


def backfill_reports(
    queue: QueueStore,
    server_id: str,
    runs: Path,
    logs: Path,
    gpu_models: Callable[[], dict[str, str]],
) -> Iterator[None]:
    """Walk the terminal index once per Worker start, newest first, in short slices."""
    before = None
    retrying = False
    while True:
        try:
            if shutil.disk_usage(logs).free < LOW_DISK_BYTES:
                yield
                continue
            deadline = time.monotonic() + BACKFILL_SECONDS
            page = queue.history(server_id=server_id, before=before, limit=BACKFILL_PAGE_SIZE)
        except (OSError, RuntimeError, ValueError):
            if not retrying:
                logger.warning(
                    "Could not read history for report backfill, will retry", exc_info=True
                )
            retrying = True
            yield
            continue
        retrying = False
        if not page:
            return
        for item in page:
            run_id = item.run_id
            if item.started_at is None or (runs / run_id / "metrics.json").exists():
                continue
            if not (logs / run_id).is_dir():
                continue
            try:
                job = queue.get(run_id)
                if job.allocation and job.allocation.server_id == server_id:
                    save_reports(job, runs, logs, gpu_models, historical=True)
            except Exception:
                logger.warning("Could not backfill reports for %s", run_id, exc_info=True)
            if time.monotonic() >= deadline:
                break
        assert item.finished_at is not None
        before = item.finished_at, item.run_id, server_id
        yield


def saved_reports(
    job: JobRecord, runs: Path, gpu_models: Callable[[], dict[str, str]]
) -> dict[str, Any] | None:
    if not job.status.terminal or not job.launch:
        return None
    try:
        data = json.loads((runs / job.run_id / "metrics.json").read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("started_at") != job.launch.started_at.isoformat():
        return None
    result = {k: data[k] for k in ("progress", "compute") if isinstance(data.get(k), dict)}
    compute = result.get("compute", {})
    if job.allocation and compute.get("issue") == "gpu_unknown":
        restore_peaks(compute, list(job.allocation.gpu_uuids.values()), gpu_models())
    if data.get("report_status") in ("partial", "none"):
        result["report_status"] = data["report_status"]
    return result or None


def batch_metrics(
    job: JobRecord, runs: Path, now: datetime, report: dict[str, Any]
) -> dict[str, Any]:
    """A batch must not rescan every old training log when summaries are absent."""
    if not job.launch or not job.allocation:
        return {"job_gpu_hours": 0.0}
    end = supervisor_exit(job, runs, now) or job.finished_at or now
    duration = max(0.0, (end - job.launch.started_at).total_seconds())
    result: dict[str, Any] = {
        "job_gpu_hours": round(duration * len(job.allocation.gpu_indices) / 3600, 4)
    }
    if peaks := memory_peaks(runs, job, end):
        result["memory_peaks"] = peaks
    result.update(report)
    return result


def recap_compute(
    record: JobRecord, runs_directory: Path, models: Callable[[], dict[str, str]]
) -> RecapCompute | None:
    """Only read the saved summary. A missing file never triggers a console scan."""
    if not record.status.terminal or not record.launch:
        return None
    try:
        saved = saved_reports(record, runs_directory, models)
        if not saved:
            return RecapCompute(status="not_saved")
        compute = saved.get("compute", {})
        phases = compute.get("phases", [])
        if compute.get("issue") in ("invalid_record", "above_peak") or any(
            phase.get("issue") == "above_peak" for phase in phases
        ):
            return RecapCompute(status="implausible")
        if not phases:
            if saved.get("report_status") == "partial":
                return RecapCompute(status="not_saved")
            return RecapCompute(status="none")
        # The top-level value is the latest interval, already included in phases.
        # Each phase counter includes all ranks, even on shared cards.
        counts = [phase["flops"] for phase in phases]
        if any(isinstance(n, bool) or not math.isfinite(n) or n <= 0 for n in counts):
            return RecapCompute(status="implausible")
        return RecapCompute(
            status="incomplete" if compute.get("possibly_incomplete") else "reported",
            flops=math.fsum(counts),
        )
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        # A damaged derived file should not hide other jobs on the same page.
        return RecapCompute(status="implausible")
