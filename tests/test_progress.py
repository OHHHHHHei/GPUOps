import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from gpuops import __version__
from gpuops.models import Allocation, JobSpec, JobStatus, LaunchInfo
from gpuops.worker import rpc as worker_rpc
from gpuops.worker.rpc import WorkerRpc

NOW = datetime(2026, 7, 19, 8, tzinfo=timezone.utc)
STARTED = NOW - timedelta(hours=1)


def line(current=20, total=100, *, ago=0, elapsed=None, phase="training"):
    return "GPUOPS_PROGRESS " + json.dumps(
        {
            "phase": phase,
            "current": current,
            "total": total,
            "elapsed_seconds": 3600 - ago if elapsed is None else elapsed,
            "timestamp": NOW.timestamp() - ago,
        }
    )


@pytest.fixture
def rpc(tmp_path):
    rpc = WorkerRpc(
        tmp_path, server_id="gpu01", clock=lambda: NOW, readiness_probe=lambda: (True, "ready")
    )
    spec = JobSpec.model_validate(
        {
            "id": "train",
            "project": "demo",
            "command": ["python", "train.py"],
            "working_directory": "/tmp",
            "resources": {"host": "gpu01"},
        }
    )
    rpc.queue.enqueue(spec, run_id="run-001", now=STARTED)
    return rpc


def start(rpc):
    allocation = Allocation(
        server_id="gpu01",
        gpu_indices=[0],
        worker_id="worker",
        lease_token="token",
        leased_at=STARTED,
        lease_expires_at=NOW,
    )
    rpc.queue.transition("run-001", JobStatus.LEASED, allocation=allocation, now=STARTED)
    rpc.queue.transition("run-001", JobStatus.STARTING, now=STARTED)
    launch = LaunchInfo(pid=1, started_at=STARTED)
    rpc.queue.transition("run-001", JobStatus.RUNNING, launch=launch, now=STARTED)


def progress(rpc, *lines):
    if lines:
        directory = rpc.logs_directory / "run-001"
        directory.mkdir(exist_ok=True)
        (directory / "console.log").write_text("\n".join(lines))
    response = rpc.handle(
        {
            "api_version": worker_rpc.RPC_API_VERSION,
            "release": __version__,
            "method": "show",
            "params": {"run_id": "run-001", "explain": True},
        }
    )
    assert response["ok"], response
    # The RPC command prints this response as UTF-8.
    json.dumps(response, ensure_ascii=False).encode()
    return response["result"]["explanation"]["details"].get("progress")


def test_running_job_reports_progress_with_an_eta_for_the_current_phase(rpc):
    assert progress(rpc) is None  # Queued, without a launch.
    start(rpc)
    assert progress(rpc) is None  # No log yet.
    assert progress(rpc, line(10, ago=100), "\x1b[0m" + line(20), "loss=0.5") == {
        "phase": "training",
        "current": 20,
        "total": 100,
        "observed_at": NOW.isoformat(),
        "eta_seconds": 800.0,
    }


def test_reports_are_joined_across_rotated_logs(rpc):
    start(rpc)
    latest = line(20)
    directory = rpc.logs_directory / "run-001"
    directory.mkdir(exist_ok=True)
    for name, text in (
        ("console.log.2", line(10, ago=100) + "\n"),
        ("console.log.1", latest[:30]),
        ("console.log", latest[30:] + "\n"),
    ):
        path = directory / name
        path.write_text(text)
        os.utime(path, (100, 100))  # A Linux tmpfs can give all three files the same mtime.
    assert progress(rpc)["eta_seconds"] == 800


@pytest.mark.parametrize(
    "latest,extra",
    [
        (line(20, None), {}),
        (line(100), {}),
        (line(20, 200), {}),
        (line(20, ago=601), {"stale": True}),
        (line(100, ago=601), {"stale": True}),
    ],
)
def test_eta_is_omitted_without_reliable_evidence(rpc, latest, extra):
    start(rpc)
    shown = progress(rpc, line(10, ago=700), line(15, ago=650), latest)
    record = json.loads(latest.split(" ", 1)[1])
    observed = datetime.fromtimestamp(record["timestamp"], timezone.utc).isoformat()
    assert shown == {
        **{key: record[key] for key in ("phase", "current", "total")},
        "observed_at": observed,
        **extra,
    }


@pytest.mark.parametrize("status", [JobStatus.FAILED, JobStatus.CANCELLED])
def test_ended_job_keeps_its_last_valid_progress_without_an_eta(rpc, status):
    start(rpc)
    if status == JobStatus.CANCELLED:
        rpc.queue.transition("run-001", JobStatus.CANCEL_REQUESTED, now=NOW)
    rpc.queue.transition("run-001", status, now=NOW)
    shown = progress(rpc, line(10, ago=900), line(20, ago=800), line(30)[:40])
    assert shown == {
        "phase": "training",
        "current": 20,
        "total": 100,
        "observed_at": (NOW - timedelta(seconds=800)).isoformat(),
    }


@pytest.mark.parametrize(
    "bad",
    [
        "GPUOPS_PROGRESS",
        "GPUOPS_PROGRESS []",
        "GPUOPS_PROGRESS " + "[" * 100_000,
        line(phase="\ud83d"),
        line(elapsed=10**400),
        line(elapsed=float("nan")),
        line().replace('"timestamp": ', '"timestamp": 1e300, "x": '),
        line(ago=4000),
        line(ago=-6),
    ],
)
def test_unusable_records_never_fail_the_query_or_replace_valid_progress(rpc, bad):
    start(rpc)
    assert progress(rpc, bad) is None
    assert progress(rpc, line(10, ago=100), line(20, ago=50), bad)["current"] == 20


def test_huge_counts_do_not_overflow_the_eta(rpc):
    start(rpc)
    for current in (2, 10**399):
        shown = progress(rpc, line(1, 10**400, ago=100), line(current, 10**400))
        assert shown["total"] == 10**400
        assert "eta_seconds" not in shown


def test_unreadable_log_and_binary_output_do_not_fail_the_query(rpc, monkeypatch):
    start(rpc)
    directory = rpc.logs_directory / "run-001"
    directory.mkdir()
    (directory / "console.log").write_bytes(b"\xff\x00\r" + line().encode() + b"\n\xfe")
    assert progress(rpc)["current"] == 20

    def unreadable(run_id, tail_bytes):
        raise PermissionError(run_id)

    monkeypatch.setattr(rpc, "_read_console", unreadable)
    assert progress(rpc) is None


def test_only_the_explained_query_reads_a_bounded_log_tail(rpc, monkeypatch):
    start(rpc)
    monkeypatch.setattr(worker_rpc, "PROGRESS_TAIL_BYTES", 1000)
    assert progress(rpc, line(), "x" * 500)["current"] == 20
    assert progress(rpc, line(), "x" * 1000) is None

    monkeypatch.setattr(rpc, "_read_console", None)
    rpc.show({"run_id": "run-001"})
    rpc.list({})
    rpc.watch({"run_ids": ["run-001"]})
    rpc.recap({"since": STARTED.isoformat()})


def test_worker_imports_progress_without_web_dependencies():
    code = (
        "import sys\n"
        "for name in ('fastapi', 'starlette', 'jinja2', 'uvicorn'): sys.modules[name] = None\n"
        "import gpuops.worker.rpc, gpuops.progress\n"
        "assert not any(name.startswith('gpuops.web') for name in sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
