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
        "eta_status": "estimated",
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
        (line(20, None), {"eta_status": "unknown_total"}),
        (line(100), {"eta_status": "complete"}),
        (line(20, 200), {"eta_status": "too_few_reports"}),
        (line(20, ago=601), {"stale": True, "eta_status": "stale"}),
        (line(100, ago=601), {"stale": True, "eta_status": "complete"}),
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
        "eta_status": "not_running",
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


def test_latest_bad_report_explains_missing_eta_and_keeps_last_valid_step(rpc):
    start(rpc)
    for last, reason in [
        (line()[:40], "invalid_record"),
        (line(ago=4000, elapsed=1), "before_start"),
        (line(ago=-6), "future_record"),
    ]:
        shown = progress(rpc, line(10, ago=100), line(20, ago=50), last)
        assert shown["current"] == 20 and shown["eta_status"] == reason
        assert "eta_seconds" not in shown


def test_stale_progress_needs_attention_even_if_worker_reports_activity(rpc, monkeypatch):
    start(rpc)
    monkeypatch.setattr(rpc, "_job_health", lambda: {"run-001": {"status": "active"}})
    progress(rpc, line(ago=601))
    result = rpc.show({"run_id": "run-001", "explain": True})
    assert result["explanation"]["next_action"] == "inspect_logs"


def test_huge_counts_do_not_overflow_the_eta(rpc):
    start(rpc)
    for current in (2, 10**399):
        shown = progress(rpc, line(1, 10**400, ago=100), line(current, 10**400))
        assert shown["total"] == 10**400
        assert shown["eta_status"] == "invalid_rate"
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


@pytest.mark.parametrize(
    ("last", "category", "evidence", "action"),
    [
        (
            "torch.cuda.OutOfMemoryError: secret",
            "cuda_out_of_memory",
            "cuda_oom_exception",
            "review_gpu_memory",
        ),
        (
            "torch.OutOfMemoryError: CUDA out of memory. secret",
            "cuda_out_of_memory",
            "cuda_oom_exception",
            "review_gpu_memory",
        ),
        (
            "RuntimeError: CUDA error: out of memory",
            "cuda_out_of_memory",
            "cuda_oom_exception",
            "review_gpu_memory",
        ),
        ("OSError: [Errno 28] secret", "disk_full", "ENOSPC", "check_disk_space"),
        ("OSError: [Errno 122] secret", "quota_exceeded", "EDQUOT", "check_quota"),
        ("PermissionError: [Errno 13] secret", "permission_denied", "EACCES", "check_permissions"),
        ("FileNotFoundError: [Errno 2] secret", "file_not_found", "ENOENT", "check_file_paths"),
        (
            "ModuleNotFoundError: secret",
            "module_not_found",
            "ModuleNotFoundError",
            "check_environment",
        ),
        (
            "ValueError: simulated CUDA out of memory",
            "python_exception",
            "ValueError",
            "inspect_logs",
        ),
        ("AssertionError", "python_exception", "AssertionError", "inspect_logs"),
        ("TypeError: secret", "python_exception", "TypeError", "inspect_logs"),
        ("PrivateProjectError: secret", "unknown", "inconclusive", "inspect_logs"),
        ("OSError: [Errno 28] secret\nretry succeeded", "unknown", "inconclusive", "inspect_logs"),
        ("OSError: [Errno 28] secret\n" + line(7), "disk_full", "ENOSPC", "check_disk_space"),
    ],
)
def test_failure_hint_shares_progress_read_and_never_quotes_logs(
    rpc, monkeypatch, last, category, evidence, action
):
    start(rpc)
    rpc.queue.transition("run-001", JobStatus.FAILED, now=NOW, exit_code=1)
    directory = rpc.logs_directory / "run-001"
    directory.mkdir(exist_ok=True)
    (directory / "console.log").write_text(
        f"{line(7)}\n[rank0]: Traceback (most recent call last):\n"
        f"[rank0]:   File /secret\n[rank0]: \x1b[31m{last}\x1b[0m\n"
    )
    calls = []
    read = rpc._read_console

    def count(*args):
        calls.append(args)
        return read(*args)

    monkeypatch.setattr(rpc, "_read_console", count)
    response = rpc.show({"run_id": "run-001", "explain": True})
    # A pre-summary failed job gets one read of its retained console, traceback included.
    assert calls == [("run-001", 12 * 1024 * 1024)]
    assert "secret" not in json.dumps(response)
    explanation = response["explanation"]
    assert explanation["details"]["progress"]["current"] == 7
    assert explanation["details"]["failure"] == {"category": category, "evidence": evidence}
    assert explanation["next_action"] == action


def test_failure_requires_strong_evidence_and_prefers_launch_error(rpc):
    from gpuops.worker.failure import failure_hint

    start(rpc)
    record = rpc.queue.transition("run-001", JobStatus.FAILED, now=NOW, exit_code=1)
    assert (
        rpc.show({"run_id": "run-001", "explain": True})["explanation"]["details"]["failure"][
            "category"
        ]
        == "unknown"
    )
    plain = b"RuntimeError: CUDA out of memory"
    tail = b"Traceback (most recent call last):\n" + plain
    assert failure_hint(record, plain).category == "unknown"
    final_compute = "GPUOPS_COMPUTE " + json.dumps(
        {
            "phase": "training",
            "flops": 1e13,
            "precision": "bf16",
            "elapsed_seconds": 3000,
            "timestamp": NOW.timestamp(),
        }
    )
    flush = tail + f"\n{line(1)}\n{final_compute}\n".encode()
    assert failure_hint(record, flush).category == "cuda_out_of_memory"
    recovered = flush + f"{line(2)}\n{line(3)}\n".encode()
    assert failure_hint(record, recovered).category == "unknown"
    assert failure_hint(record.model_copy(update={"exit_code": -15}), flush).category == "unknown"
    later = b"Traceback (most recent call last):\nOSError: [Errno 28] full\n"
    assert failure_hint(record, recovered + later + line(4).encode()).category == "disk_full"
    for fields in ({"exit_code": 137}, {"console_incomplete": True}):
        assert failure_hint(record.model_copy(update=fields), tail).category == "unknown"
    launch = record.model_copy(update={"launch_error": "FileNotFoundError: [Errno 2] secret"})
    assert failure_hint(launch, tail).category == "file_not_found"
