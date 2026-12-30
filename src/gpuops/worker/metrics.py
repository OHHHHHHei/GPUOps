"""Small per-run snapshots, independent of the queue and the training pipe."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from gpuops.compute import PREFIX as COMPUTE_PREFIX
from gpuops.compute import job_compute, restore_peaks
from gpuops.file_io import atomic_write_bytes
from gpuops.models import JobRecord, JobStatus
from gpuops.progress import PREFIX, job_progress
from gpuops.worker.accounting import supervisor_exit
from gpuops.worker.console import read_console
from gpuops.worker.memory import memory_peaks
from gpuops.worker.supervisor import CONSOLE_BACKUPS, CONSOLE_MAX_BYTES

RETAINED_BYTES = CONSOLE_MAX_BYTES * (1 + CONSOLE_BACKUPS)
PROGRESS_MARKER = PREFIX.encode()
COMPUTE_MARKER = COMPUTE_PREFIX.encode()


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
) -> None:
    """Read the retained console once after exit. Never store raw output."""
    if not (job.status.terminal and job.launch and job.finished_at):
        return
    try:
        content, names, _, truncated = read_console(logs, job.run_id, RETAINED_BYTES)
    except FileNotFoundError:
        return
    data = reports(job, content, names, truncated, job.finished_at, gpu_models)
    if not data:
        data["report_status"] = "none"
    data["started_at"] = job.launch.started_at.isoformat()
    atomic_write_bytes(
        runs / job.run_id / "metrics.json",
        json.dumps(data, separators=(",", ":"), allow_nan=False).encode(),
    )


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
