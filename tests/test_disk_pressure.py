from __future__ import annotations

import errno
import os
import signal
import sys
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from gpuops.core import queue as queue_module
from gpuops.core.queue import QueueStore
from gpuops.core.storage import StorageBudget
from gpuops.file_io import LOW_DISK_BYTES
from gpuops.models import JobSpec, JobStatus, utc_now
from gpuops.worker import Worker, runtime, supervisor_child
from gpuops.worker import supervisor_records as records
from gpuops.worker.rpc import WorkerRpc
from gpuops.worker.supervisor import DurableJobSupervisor, DurableSupervisorLauncher


def run_child(tmp_path, monkeypatch):
    # Exercise a real pipe with more data than its buffer. The child also
    # records how many times it ran independently of managed console output.
    command = [
        sys.executable,
        "-c",
        "import signal, sys\n"
        "signal.alarm(8)\n"
        "with open('starts', 'a') as f: f.write('x')\n"
        "sys.stdout.buffer.write(b'x' * 1048576)\n"
        "sys.exit(17)",
    ]
    paths = records.SupervisorPaths.create(tmp_path, "pressure")
    reserve = tmp_path / "reserve"
    reserve.touch()
    intent = records.requested_intent(
        "pressure", command, tmp_path, {}, paths.console, 65536, 1, reserve
    )
    records.atomic_write_json(paths.intent, {**intent, "launch_token": "token"})
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    lock = os.open(paths.lock, os.O_CREAT | os.O_RDWR, 0o600)
    assert supervisor_child.run_supervisor(paths.intent, lock) == 0
    assert (tmp_path / "starts").read_text() == "x"
    assert records.read_optional_json(paths.receipt)["status"] == "finished"
    assert not reserve.exists()
    result = records.SupervisorResult.from_dict(records.read_optional_json(paths.result))
    assert result.exit_code == 17
    assert result.launch_error is None
    return result


@pytest.mark.parametrize("failure", ["running", "open", "write", "rotate"])
def test_disk_full_keeps_draining_child_output(tmp_path, monkeypatch, failure):
    def full(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "no space")

    if failure == "running":
        write_json = records.atomic_write_json

        def write(path, payload):
            if payload.get("status") == "running":
                full()
            write_json(path, payload)

        monkeypatch.setattr(records, "atomic_write_json", write)
    elif failure == "rotate":
        monkeypatch.setattr(supervisor_child, "_rotate_console", full)
    else:
        original = Path.open

        def open_log(path, *args, **kwargs):
            if path.name != "console.log":
                return original(path, *args, **kwargs)
            if failure == "open":
                full()
            handle = original(path, *args, **kwargs)
            handle.write = full
            return handle

        monkeypatch.setattr(Path, "open", open_log)
    assert run_child(tmp_path, monkeypatch).console_incomplete


def test_console_resumes_after_a_gap_and_keeps_the_incomplete_flag(tmp_path, monkeypatch):
    original = supervisor_child.pump_console
    attempts = 0

    def capture(stream, path, max_bytes, backups):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            assert stream.read1(1024)
            raise OSError(errno.ENOSPC, "no space")
        return original(stream, path, max_bytes, backups)

    monkeypatch.setattr(supervisor_child, "pump_console", capture)
    monkeypatch.setattr(supervisor_child, "SPACE_RETRY_SECONDS", 0)
    assert run_child(tmp_path, monkeypatch).console_incomplete
    assert attempts == 2
    assert (tmp_path / "pressure/console.log").stat().st_size > 0


def test_finished_receipt_and_result_retry_in_order(tmp_path, monkeypatch):
    saved = records.atomic_write_json
    attempts = []
    unlink = Path.unlink
    release_failed = False

    def release(path, **kwargs):
        nonlocal release_failed
        if path.name == "reserve" and not release_failed:
            release_failed = True
            raise OSError(errno.ENOSPC, "no space for metadata")
        return unlink(path, **kwargs)

    def write(path, payload):
        if path.name == "result.json" or payload.get("status") == "finished":
            assert records.lock_is_held(path.parent / "launch.lock")
            assert (tmp_path / "reserve").exists() == (path.name == "receipt.json")
            attempts.append((path.name, payload))
            if len(attempts) in {1, 3}:
                raise OSError(errno.EDQUOT, "quota exhausted")
        saved(path, payload)

    monkeypatch.setattr(records, "atomic_write_json", write)
    monkeypatch.setattr(Path, "unlink", release)
    monkeypatch.setattr(supervisor_child, "SPACE_RETRY_SECONDS", 0)
    assert not run_child(tmp_path, monkeypatch).console_incomplete
    assert release_failed
    assert [p for p, _ in attempts] == ["receipt.json"] * 2 + ["result.json"] * 2
    assert attempts[0] == attempts[1]
    assert attempts[2] == attempts[3]


def test_heartbeat_space_failure_does_not_stop_the_worker(tmp_path, monkeypatch):
    saved = runtime.write_heartbeat
    running = []

    def write(path, heartbeat):
        if heartbeat.status == "running":
            running.append(heartbeat.iteration)
            if heartbeat.iteration == 1:
                raise OSError(errno.ENOSPC, "no space")
        saved(path, heartbeat)

    monkeypatch.setattr(runtime, "write_heartbeat", write)
    worker = runtime.WorkerRuntime(
        server_id="gpu",
        worker_id="worker",
        paths=runtime.RuntimePaths.from_state_directory(tmp_path),
        tick=lambda: None,
        interval_seconds=0,
        identity_reader=lambda pid: runtime.ProcessIdentity(pid, 1, "boot"),
    )
    assert worker.run_foreground(max_iterations=3, install_signal_handlers=False) == 3
    assert running == [1, 2, 3]


class LeaseOnce:
    """Lease one queued job on the first tick, then only release expired leases."""

    server_id = "gpu"
    worker_id = "worker"

    def __init__(self, store):
        self.store = store
        self.clock = utc_now
        self.leased = False

    def tick(self):
        self.store.release_expired_leases(self.clock())
        if self.leased:
            return []
        self.leased = True
        return [lease(self.store)]


def lease(store):
    record = store.lease(
        "job",
        server_id="gpu",
        gpu_indices=[0],
        gpu_uuids={0: "GPU-0"},
        worker_id="worker",
        ttl=timedelta(seconds=30),
        expected_revision=store.get("job").revision,
    )

    class Decision:
        run_id = record.run_id
        lease_token = record.allocation.lease_token

    return Decision


def queued_worker(tmp_path):
    storage = StorageBudget(tmp_path / "state")
    store = QueueStore(tmp_path / "state/queue", storage=storage)
    spec = JobSpec(
        id="job",
        project="tests",
        command=[sys.executable, "-c", "open('starts', 'a').write('x')"],
        working_directory=str(tmp_path),
        resources={"host": "gpu", "gpu_count": 1},
    )
    store.enqueue(spec, run_id="job")
    supervisor = DurableJobSupervisor(tmp_path / "state/runs", storage=storage)
    return Worker(store, LeaseOnce(store), DurableSupervisorLauncher(supervisor)), supervisor


def assert_job_runs_once(worker, supervisor, tmp_path):
    deadline = time.monotonic() + 10
    while not worker.store.get("job").status.terminal and time.monotonic() < deadline:
        worker.tick()
        time.sleep(0.05)
    assert worker.store.get("job").status == JobStatus.SUCCEEDED
    assert (tmp_path / "starts").read_text() == "x"
    assert not list(supervisor.storage.reservation_directory.iterdir())


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
@pytest.mark.parametrize("stage", ["reserve", "intent", "intent_published"])
def test_launch_waits_for_space_and_starts_once(tmp_path, monkeypatch, stage, code):
    worker, supervisor = queued_worker(tmp_path)

    def full(*_args, **_kwargs):
        raise OSError(code, "no space")

    with monkeypatch.context() as pressure:
        if stage == "reserve":
            pressure.setattr(supervisor.storage, "reserve_log_capacity", full)
        else:
            write_json = records.atomic_write_json

            def write(path, payload):
                if stage == "intent_published":
                    write_json(path, payload)
                full()

            pressure.setattr(records, "atomic_write_json", write)
        # The first tick launches a leased job; the next one recovers STARTING.
        for _ in range(2):
            assert "waiting for disk space" in worker.tick().errors["job"]
            assert worker.store.get("job").status == JobStatus.STARTING
        assert not (tmp_path / "starts").exists()
    assert_job_runs_once(worker, supervisor, tmp_path)


def test_cancel_after_supervisor_cannot_publish_first_receipt(tmp_path, monkeypatch):
    worker, supervisor = queued_worker(tmp_path)
    supervisor.receipt_timeout_seconds = 0
    spawn = Mock(return_value=Mock(poll=Mock(return_value=125)))
    monkeypatch.setattr("gpuops.worker.supervisor.subprocess.Popen", spawn)

    worker.tick()
    assert worker.store.get("job").status == JobStatus.STARTING
    assert list(supervisor.storage.reservation_directory.iterdir())
    worker.store.request_cancel("job")
    assert worker.tick().cancelled == ["job"]
    assert not list(supervisor.storage.reservation_directory.iterdir())
    spawn.assert_called_once()


def test_running_record_failure_does_not_launch_again(tmp_path, monkeypatch):
    worker, supervisor = queued_worker(tmp_path)
    write = queue_module.atomic_write_bytes

    def full(path, payload, **kwargs):
        if b'"status": "running"' in payload:
            raise OSError(errno.ENOSPC, "no space")
        write(path, payload, **kwargs)

    with monkeypatch.context() as pressure:
        pressure.setattr(queue_module, "atomic_write_bytes", full)
        for _ in range(2):
            assert "job" in worker.tick().errors
            assert worker.store.get("job").status == JobStatus.STARTING
    assert_job_runs_once(worker, supervisor, tmp_path)


def test_lease_returns_to_queue_when_starting_cannot_be_recorded(tmp_path, monkeypatch):
    worker, supervisor = queued_worker(tmp_path)
    write = queue_module.atomic_write_bytes

    def full(path, payload, **kwargs):
        if b'"status": "starting"' in payload:
            raise OSError(errno.ENOSPC, "no space")
        write(path, payload, **kwargs)

    with monkeypatch.context() as pressure:
        pressure.setattr(queue_module, "atomic_write_bytes", full)
        assert "waiting for disk space" in worker.tick().errors["job"]
        assert worker.store.get("job").status == JobStatus.LEASED
    worker.scheduler.clock = lambda: utc_now() + timedelta(seconds=31)
    worker.tick()
    assert worker.store.get("job").status == JobStatus.QUEUED
    worker.scheduler.clock = utc_now
    worker.scheduler.leased = False
    assert_job_runs_once(worker, supervisor, tmp_path)


def test_explanation_asks_for_disk_space_before_a_restart(tmp_path, monkeypatch):
    worker, _ = queued_worker(tmp_path)
    rpc = WorkerRpc(
        tmp_path / "state",
        server_id="gpu",
        queue=worker.store,
        readiness_probe=lambda: (False, "heartbeat is stale"),
    )

    def explain(free):
        monkeypatch.setattr(rpc, "_disk_free_bytes", lambda: free)
        return rpc.show({"run_id": "job", "explain": True})["explanation"]

    low = explain(LOW_DISK_BYTES - 1)
    assert low["code"] == "worker_unavailable"
    assert low["next_action"] == "free_disk_space"
    assert low["details"]["disk_free_bytes"] == LOW_DISK_BYTES - 1
    for free in (LOW_DISK_BYTES, None):
        assert explain(free)["next_action"] == "start_worker"

    lease(worker.store)
    worker.store.transition("job", JobStatus.STARTING)
    assert explain(LOW_DISK_BYTES - 1)["next_action"] == "free_disk_space"
    assert explain(LOW_DISK_BYTES)["next_action"] == "wait"
