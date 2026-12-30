"""Combine job health and declared result files for read-only queries."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from gpuops.models import JobRecord, JobStatus
from gpuops.worker.health import read_health_history, unknown_health

RESULT_PATH_KEY = "result_path"
PROBE_TIMEOUT_SECONDS = 3.0
RECAP_PROBE_BATCH = 100
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def observe_jobs(
    records: Iterable[JobRecord],
    health: Mapping[str, Any] | None,
    runs_directory: Path,
    *,
    batch_paths: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return observations by run ID, omitting jobs with nothing to report.

    ``health`` is the map from a fresh Worker heartbeat, or None without one.
    """

    records = list(records)
    paths = {
        record.run_id: _result_path(record)
        for record in records
        if RESULT_PATH_KEY in record.spec.metadata
    }
    unique = list(dict.fromkeys(path for path, error in paths.values() if error is None))
    if batch_paths and len(unique) > RECAP_PROBE_BATCH:
        # Keep the 3 s deadline local to a small batch even on large recap pages.
        # Two probes at a time bound disk pressure and stay within the RPC deadline.
        batches = (
            unique[i : i + RECAP_PROBE_BATCH] for i in range(0, len(unique), RECAP_PROBE_BATCH)
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            probes = {k: v for batch in pool.map(_probe, batches) for k, v in batch.items()}
    else:
        probes = _probe(unique)
    observations: dict[str, dict[str, Any]] = {}
    for record in records:
        observation: dict[str, Any] = {}
        if record.status == JobStatus.RUNNING:
            if health is None:
                observation["health"] = unknown_health("No current Worker sample is available.")
            else:
                observation["health"] = health.get(record.run_id) or unknown_health(
                    "The Worker has not observed this job yet."
                )
        if record.launch is not None:
            history = read_health_history(runs_directory / record.run_id)
            if history:
                observation["health_history"] = [item.model_dump(mode="json") for item in history]
        if record.run_id in paths:
            path, error = paths[record.run_id]
            probe = {"error": error} if error else probes[path]
            observation["result"] = _result(record, path, probe)
        if observation:
            observations[record.run_id] = observation
    return observations


def _result_path(record: JobRecord) -> tuple[str, str | None]:
    declared = record.spec.metadata[RESULT_PATH_KEY]
    if not declared.strip() or "\x00" in declared:
        return declared, "result_path must be a non-empty path"
    if declared.startswith("~"):
        return declared, "result_path must be absolute or relative to working_directory"
    return str(PurePosixPath(record.spec.working_directory) / declared), None


def _probe(paths: list[str]) -> dict[str, dict[str, Any]]:
    """Return file details or an error for every path."""

    if not paths:
        return {}
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", str(Path(__file__).with_name("path_probe.py"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except OSError as error:
        reason = f"the check could not start ({error.strerror or type(error).__name__})"
        return {path: {"error": reason} for path in paths}
    reason = "the check stopped early"
    try:
        output, _ = process.communicate(
            json.dumps(sorted(paths)).encode(), timeout=PROBE_TIMEOUT_SECONDS
        )
    except subprocess.TimeoutExpired as error:
        # A process blocked on a dead mount may ignore the signal. Do not wait for it.
        process.kill()
        output = error.output or b""
        reason = "the path did not respond in time"
    results: dict[str, dict[str, Any]] = {path: {"error": reason} for path in paths}
    for line in output.splitlines():
        with suppress(ValueError):  # The last line can be incomplete after a timeout.
            path, result = json.loads(line)
            results[path] = result
    return results


def _result(record: JobRecord, path: str, probe: dict[str, Any]) -> dict[str, Any]:
    status, message = _classify(record, probe)
    modified = probe.get("modified_ns")
    return {
        "path": path,
        "status": status,
        "message": message,
        "modified_at": (
            (EPOCH + timedelta(microseconds=modified // 1000)).isoformat()
            if modified is not None
            else None
        ),
        "size_bytes": probe.get("size_bytes"),
    }


def _nanoseconds(value: datetime) -> int:
    return (value - EPOCH) // timedelta(microseconds=1) * 1000


def _classify(record: JobRecord, probe: dict[str, Any]) -> tuple[str, str]:
    if "error" in probe:
        return "unavailable", f"The result path could not be checked: {probe['error']}."
    modified = probe["modified_ns"]
    if record.launch is None:
        if record.status.terminal:
            return "not_run", "The job ended without starting."
        return "pending", "The job has not started."
    if modified is not None and modified >= _nanoseconds(record.launch.started_at):
        if record.finished_at is not None and modified > _nanoseconds(record.finished_at):
            return (
                "changed_after_finish",
                "The result was modified after this job finished, possibly by another run. "
                "Do not attribute it to this job.",
            )
        if record.status.terminal:
            return "updated", "The result was modified during this job."
        return "updated", "The result was modified by now, but the job may still be writing it."
    if not record.status.terminal:
        return "pending", "The job has not updated the result yet."
    if modified is None:
        return "missing", "The result does not exist, or its directory is empty."
    return "stale", "The result was last modified before this job started."
