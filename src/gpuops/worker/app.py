"""Composition root and lifecycle commands for a host-local GPUOps worker."""

from __future__ import annotations

import os
import socket
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from gpuops import __version__
from gpuops.cli_output import print_json
from gpuops.config import load_scheduler_settings
from gpuops.core.capacity import ALLOCATED_STATUSES
from gpuops.core.queue import QueueStore
from gpuops.core.scheduler import Scheduler
from gpuops.core.storage import StorageBudget
from gpuops.models import utc_now
from gpuops.notifications import JobNotifier
from gpuops.version import release_mismatch_message
from gpuops.worker.cuda_readiness import CudaReadiness
from gpuops.worker.health import JobHealthObserver
from gpuops.worker.holds import HoldManager
from gpuops.worker.metrics import backfill_reports, save_reports
from gpuops.worker.runtime import (
    RuntimePaths,
    WorkerHeartbeat,
    WorkerProcessState,
    WorkerProcessStatus,
    WorkerRuntime,
    inspect_worker,
    request_worker_stop,
    spawn_detached_worker,
)
from gpuops.worker.sampling import AsyncGpuSampler, CachedGpuProbe
from gpuops.worker.service import Worker
from gpuops.worker.supervisor import DurableJobSupervisor, DurableSupervisorLauncher

DEFAULT_STATE_DIRECTORY = Path("~/.local/state/gpuops").expanduser()
REMOTE_TOTAL_BUDGET_BYTES = 1024 * 1024 * 1024
REMOTE_INSTALL_BUDGET_BYTES = 256 * 1024 * 1024
STATE_BUDGET_BYTES = REMOTE_TOTAL_BUDGET_BYTES - REMOTE_INSTALL_BUDGET_BYTES
LOG_BUDGET_BYTES = 640 * 1024 * 1024
WORKER_LOG_MAX_BYTES = 10 * 1024 * 1024
WORKER_LOG_BACKUPS = 2
WORKER_HEARTBEAT_MAX_AGE_SECONDS = 75.0
WORKER_HEARTBEAT_FUTURE_SKEW_SECONDS = 5.0


@dataclass(frozen=True)
class WorkerReadiness:
    ready: bool
    reason: str
    release: str | None = None
    error_code: str | None = None
    fresh_heartbeat: bool = False


def worker_readiness(
    status: WorkerProcessStatus,
    *,
    server_id: str | None = None,
    now: datetime | None = None,
    max_age_seconds: float = WORKER_HEARTBEAT_MAX_AGE_SECONDS,
) -> WorkerReadiness:
    """Validate that the PID identity and heartbeat describe one live worker."""

    if status.state != WorkerProcessState.RUNNING or status.identity is None:
        return WorkerReadiness(False, f"worker process is {status.state.value}")
    if status.heartbeat is None:
        return WorkerReadiness(False, "worker heartbeat is missing")
    if status.heartbeat.get("pid") != status.identity.pid:
        return WorkerReadiness(False, "worker heartbeat PID does not match the verified process")
    if server_id is not None and status.heartbeat.get("server_id") != server_id:
        return WorkerReadiness(False, "worker heartbeat belongs to a different server id")
    release = status.release
    if release != __version__:
        heartbeat_server_id = str(status.heartbeat.get("server_id") or "SERVER_ID")
        return WorkerReadiness(
            False,
            release_mismatch_message(__version__, release, server_id or heartbeat_server_id),
            release,
            "version_mismatch",
        )
    try:
        heartbeat = WorkerHeartbeat.model_validate(status.heartbeat)
    except ValidationError:
        return WorkerReadiness(False, "worker heartbeat is invalid", release)
    current = now or utc_now()
    if heartbeat.heartbeat_at.tzinfo is None or current.tzinfo is None:
        return WorkerReadiness(False, "worker heartbeat timestamp is not timezone-aware", release)
    age = (current - heartbeat.heartbeat_at).total_seconds()
    if age < -WORKER_HEARTBEAT_FUTURE_SKEW_SECONDS:
        return WorkerReadiness(False, "worker heartbeat is implausibly in the future", release)
    if age > max_age_seconds:
        return WorkerReadiness(False, f"worker heartbeat is stale ({age:.1f}s old)", release)
    if heartbeat.status != "running":
        return WorkerReadiness(
            False,
            f"worker heartbeat status is {heartbeat.status!r}",
            release,
            fresh_heartbeat=heartbeat.status == "degraded",
        )
    return WorkerReadiness(True, "ready", release, fresh_heartbeat=True)


def build_worker_runtime(
    *,
    server_id: str,
    state_directory: Path = DEFAULT_STATE_DIRECTORY,
    interval_seconds: float = 5.0,
) -> WorkerRuntime:
    state = state_directory.expanduser()
    worker_id = f"{server_id}:{socket.gethostname()}"
    storage = StorageBudget(
        state,
        total_budget_bytes=STATE_BUDGET_BYTES,
        log_budget_bytes=LOG_BUDGET_BYTES,
    )
    store = QueueStore(state / "queue", storage=storage)
    cached_probe = CachedGpuProbe(state, server_id)
    # One checker serves the scheduler and the published GPU sample.
    cuda_readiness = CudaReadiness()
    settings = load_scheduler_settings()
    holds = HoldManager(store, cached_probe)
    scheduler = Scheduler(
        store,
        cached_probe,
        server_id=server_id,
        worker_id=worker_id,
        settings=settings,
        confirmation_provider=holds,
        preferred_gpus=holds.children,
        gpu_ready=cuda_readiness,
    )
    runs_directory = state / "runs"
    supervisor = DurableJobSupervisor(runs_directory, storage=storage)
    health = JobHealthObserver(
        storage.logs_directory, runs_directory, gpu_snapshot=cached_probe.snapshot
    )
    worker = Worker(store, scheduler, DurableSupervisorLauncher(supervisor), health, holds)
    return WorkerRuntime(
        server_id=server_id,
        worker_id=worker_id,
        paths=RuntimePaths.from_state_directory(state),
        tick=worker.tick,
        on_terminal=lambda run_id: save_reports(
            store.get(run_id), runs_directory, storage.logs_directory, cached_probe.gpu_models
        ),
        report_backfill=backfill_reports(
            store, server_id, runs_directory, storage.logs_directory, cached_probe.gpu_models
        ),
        interval_seconds=interval_seconds,
        sampler_factory=lambda: AsyncGpuSampler(
            state,
            server_id,
            gpu_unavailable=cuda_readiness.unavailable,
            verified_hold=holds.verified_hold,
            active_jobs=lambda: store.list(set(ALLOCATED_STATUSES)),
            max_jobs_per_gpu=settings.max_jobs_per_gpu,
        ),
        notifier_factory=lambda: JobNotifier(store, server_id, state),
    )


def run_worker(
    *,
    server_id: str,
    state_directory: Path = DEFAULT_STATE_DIRECTORY,
    interval_seconds: float = 5.0,
    once: bool = False,
) -> int:
    runtime = build_worker_runtime(
        server_id=server_id,
        state_directory=state_directory,
        interval_seconds=interval_seconds,
    )
    runtime.run_foreground(max_iterations=1 if once else None)
    return 0


def start_worker(
    *,
    server_id: str,
    state_directory: Path = DEFAULT_STATE_DIRECTORY,
    interval_seconds: float = 5.0,
    wait_seconds: float = 3.0,
) -> dict[str, Any]:
    state = state_directory.expanduser()
    paths = RuntimePaths.from_state_directory(state)
    status = inspect_worker(paths)
    if status.state == WorkerProcessState.RUNNING:
        readiness = worker_readiness(status, server_id=server_id)
        if readiness.ready:
            assert status.identity is not None
            return {"started": False, "status": status.state.value, "pid": status.identity.pid}
        request_worker_stop(paths)
        deadline = time.monotonic() + max(0.0, wait_seconds)
        while time.monotonic() < deadline:
            if inspect_worker(paths).state != WorkerProcessState.RUNNING:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError(f"cannot replace unhealthy worker: {readiness.reason}")

    storage = StorageBudget(
        state,
        total_budget_bytes=STATE_BUDGET_BYTES,
        log_budget_bytes=LOG_BUDGET_BYTES,
    )
    log_path = storage.prepare_log_file("worker/worker.log")
    _rotate_worker_log(log_path)
    argv = [
        sys.executable,
        "-m",
        "gpuops",
        "worker",
        "run",
        "--server-id",
        server_id,
        "--state-dir",
        str(state),
        "--interval",
        str(interval_seconds),
    ]
    spawned_pid = spawn_detached_worker(argv, stdout_path=log_path)
    deadline = time.monotonic() + max(0.0, wait_seconds)
    while time.monotonic() < deadline:
        current = inspect_worker(paths)
        if worker_readiness(current, server_id=server_id).ready:
            assert current.identity is not None
            return {"started": True, "status": "running", "pid": current.identity.pid}
        time.sleep(0.05)
    return {"started": True, "status": "starting", "pid": spawned_pid}


def stop_worker(*, state_directory: Path = DEFAULT_STATE_DIRECTORY) -> dict[str, Any]:
    paths = RuntimePaths.from_state_directory(state_directory.expanduser())
    stopped = request_worker_stop(paths)
    return {"stop_requested": stopped, "status": "stopping" if stopped else "not-running"}


def worker_status(*, state_directory: Path = DEFAULT_STATE_DIRECTORY) -> dict[str, Any]:
    status = inspect_worker(RuntimePaths.from_state_directory(state_directory.expanduser()))
    heartbeat_server_id = (
        str(status.heartbeat.get("server_id"))
        if status.heartbeat is not None and status.heartbeat.get("server_id")
        else None
    )
    readiness = worker_readiness(status, server_id=heartbeat_server_id)
    return {
        "status": status.state.value,
        "ready": readiness.ready,
        "reason": readiness.reason,
        "release": status.release,
        "identity": (
            {
                "pid": status.identity.pid,
                "start_time_ticks": status.identity.start_time_ticks,
                "boot_id": status.identity.boot_id,
            }
            if status.identity is not None
            else None
        ),
        "heartbeat": status.heartbeat,
    }


def render_worker_result(value: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print_json(value)
        return
    print(value.get("status", "unknown"))


def _rotate_worker_log(path: Path) -> None:
    try:
        if path.stat().st_size < WORKER_LOG_MAX_BYTES:
            return
    except FileNotFoundError:
        return
    oldest = path.with_name(f"{path.name}.{WORKER_LOG_BACKUPS}")
    oldest.unlink(missing_ok=True)
    for index in range(WORKER_LOG_BACKUPS - 1, 0, -1):
        source = path.with_name(f"{path.name}.{index}")
        if source.exists():
            os.replace(source, path.with_name(f"{path.name}.{index + 1}"))
    os.replace(path, path.with_name(f"{path.name}.1"))
