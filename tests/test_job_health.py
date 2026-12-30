from __future__ import annotations

import errno
import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpuops import __version__
from gpuops.core.queue import QueueStore
from gpuops.core.resources import GpuResource, ServerResourceSnapshot
from gpuops.file_io import atomic_write_bytes
from gpuops.models import Allocation, JobRecord, JobSpec, JobStatus, LaunchInfo, OutputDiskStatus
from gpuops.worker import observation
from gpuops.worker.health import JobHealth, JobHealthObserver, read_health_history
from gpuops.worker.rpc import WorkerRpc
from gpuops.worker.runtime import ProcessIdentity, WorkerProcessState, WorkerProcessStatus
from gpuops.worker.service import Worker

START = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
TICKS = os.sysconf("SC_CLK_TCK")
LEADER = 100


class Server:
    """A fake procfs, console log and GPU sample behind a real observer."""

    def __init__(self, root: Path) -> None:
        self.proc = root / "proc"
        self.logs = root / "logs"
        self.runs = root / "runs"
        (self.runs / "run").mkdir(parents=True)
        self.now = START
        self.gpu_percent = 0.0
        self.disks: dict[str, OutputDiskStatus] = {}
        (self.proc / "sys/kernel/random").mkdir(parents=True)
        (self.proc / "sys/kernel/random/boot_id").write_text("boot\n")
        self.cpu: dict[int, float] = {}
        self.records = [record()]
        self.process(LEADER)
        self.restart_worker()

    def restart_worker(self) -> None:
        self.observer = JobHealthObserver(
            self.logs,
            self.runs,
            gpu_snapshot=self.gpus,
            clock=lambda: self.now,
            proc_root=self.proc,
        )

    def gpus(self) -> ServerResourceSnapshot:
        return ServerResourceSnapshot(
            server_id="gpu01",
            sampled_at=self.now,
            healthy=True,
            gpus=[
                GpuResource(
                    index=0,
                    uuid="GPU-0",
                    memory_total_mib=100,
                    memory_used_mib=50,
                    utilization_percent=self.gpu_percent,
                    process_count=1,
                    idle=False,
                )
            ],
        )

    def process(
        self,
        pid: int,
        *,
        parent: int = 1,
        session: int = LEADER,
        state: str = "S",
        start: int = 7,
    ) -> None:
        self.cpu.setdefault(pid, 0)
        fields = [state, parent, pid, session, *[0] * 7]
        fields += [int(self.cpu[pid] * TICKS), 0, *[0] * 6, start, 0]
        directory = self.proc / str(pid)
        directory.mkdir(exist_ok=True)
        (directory / "stat").write_text(f"{pid} (py) thon) " + " ".join(map(str, fields)))

    def exit(self, pid: int) -> None:
        shutil.rmtree(self.proc / str(pid))

    def log(self, text: str, run_id: str = "run") -> None:
        path = self.logs / run_id / "console.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(text + "\n")
        os.utime(path, (self.now.timestamp(), self.now.timestamp()))

    def progress(self, current: int, total: int | None = 100, phase: str = "training") -> None:
        value = {
            "phase": phase,
            "current": current,
            "total": total,
            "elapsed_seconds": 1.0,
            "timestamp": self.now.timestamp(),
        }
        self.log("GPUOPS_PROGRESS " + json.dumps(value))

    def observe(self) -> JobHealth:
        return self.observer.observe(self.records, self.disks)["run"]

    def run(self, minutes: int, *, busy: int | None = None, **process: object) -> JobHealth:
        """Advance in one-minute steps, optionally using CPU in one process."""

        result = self.observe()
        for _ in range(minutes):
            self.now += timedelta(minutes=1)
            if busy is not None:
                self.cpu[busy] += 30
                self.process(busy, **process)  # type: ignore[arg-type]
            result = self.observe()
        return result


def record(
    *,
    status: JobStatus = JobStatus.RUNNING,
    exclusive: bool = True,
    result_path: str | None = None,
    working_directory: str = "/work",
    launched: bool = True,
) -> JobRecord:
    spec = JobSpec(
        id="train",
        project="health",
        command=["python", "train.py"],
        working_directory=working_directory,
        resources={"exclusive": exclusive, "memory_mib": 10},
        metadata={} if result_path is None else {"result_path": result_path},
    )
    return JobRecord(
        run_id="run",
        spec=spec,
        status=status,
        created_at=START,
        updated_at=START,
        allocation=Allocation(
            server_id="gpu01",
            gpu_indices=[0],
            gpu_uuids={0: "GPU-0"},
            worker_id="worker",
            lease_token="token",
            leased_at=START,
            lease_expires_at=START + timedelta(seconds=30),
        ),
        launch=(
            LaunchInfo(pid=LEADER, started_at=START, start_ticks=7, boot_id="boot")
            if launched
            else None
        ),
        finished_at=START + timedelta(hours=1) if status.terminal else None,
    )


@pytest.fixture
def server(tmp_path: Path) -> Server:
    return Server(tmp_path)


def test_quiet_evaluation_with_cpu_activity_stays_active(server: Server) -> None:
    health = server.run(180, busy=LEADER)
    assert health.status == "active"
    assert "Progress is not reported" in health.message
    assert health.last_activity_at == server.now


def test_silence_becomes_a_possible_stall_and_recovers(server: Server) -> None:
    server.log("loading")
    assert server.run(19).status == "active"
    health = server.run(1)
    assert health.status == "possibly_stalled"
    assert health.last_activity_at == START
    server.log("step")
    assert server.run(1).status == "active"


@pytest.mark.parametrize("order", ["compute first", "progress first"])
@pytest.mark.parametrize(
    ("precision", "status"),
    # An invalid report is ordinary output, like an invalid progress record.
    [("bf16", "possibly_stalled"), (None, "active")],
)
def test_compute_reports_do_not_hide_stuck_progress(
    server: Server, order: str, precision: str | None, status: str
) -> None:
    def compute() -> None:
        value = {
            "phase": "training",
            "flops": 1e15,
            "elapsed_seconds": 60.0,
            "timestamp": server.now.timestamp(),
            "precision": precision,
        }
        server.log("\x1b[0mGPUOPS_COMPUTE " + json.dumps(value))

    server.progress(10)
    server.run(1)
    for _ in range(40):
        if order == "compute first":
            compute()
        server.progress(20)
        if order == "progress first":
            compute()
        health = server.run(1, busy=LEADER)
    # The last line decides, so an invalid report before progress changes nothing.
    assert health.status == ("possibly_stalled" if order == "compute first" else status)


def test_other_output_before_a_compute_report_still_counts(server: Server) -> None:
    value = {
        "phase": "training",
        "flops": 1e15,
        "elapsed_seconds": 60.0,
        "timestamp": START.timestamp(),
        "precision": "bf16",
    }
    server.progress(20)
    for _ in range(40):
        server.log("evaluating")
        server.log("GPUOPS_COMPUTE " + json.dumps(value))
        health = server.run(1, busy=LEADER)
    assert health.status == "active"


def test_idle_wakeups_are_not_activity(server: Server) -> None:
    for _ in range(25):
        server.cpu[LEADER] += 1
        server.process(LEADER)
        health = server.run(1)
    assert health.status == "possibly_stalled"


@pytest.mark.parametrize(("exclusive", "status"), [(True, "active"), (False, "possibly_stalled")])
def test_card_utilization_only_counts_for_an_exclusive_job(
    server: Server, exclusive: bool, status: str
) -> None:
    server.records = [record(exclusive=exclusive)]
    server.gpu_percent = 90
    assert server.run(30).status == status


def test_shared_jobs_are_judged_by_their_own_processes(server: Server) -> None:
    other = record(exclusive=False).model_copy(
        update={
            "run_id": "other",
            "launch": LaunchInfo(pid=200, started_at=START, start_ticks=7, boot_id="boot"),
        }
    )
    server.records = [record(exclusive=False), other]
    server.process(200, session=200)
    assert server.run(30, busy=200, session=200).status == "possibly_stalled"
    assert server.observer.observe(server.records, {})["other"].status == "active"


def test_follows_children_that_start_their_own_session(server: Server) -> None:
    server.process(101, parent=LEADER, session=101)
    assert server.run(30, busy=101, parent=LEADER, session=101).status == "active"
    # The child is still recognized after its parent exits and init adopts it.
    server.exit(LEADER)
    health = server.run(30, busy=101, parent=1, session=101)
    assert health.status == "active"
    assert "main process exited" in health.message


def test_children_left_after_the_main_process(server: Server) -> None:
    server.process(101, parent=LEADER)
    server.run(1)
    server.process(LEADER, state="Z")
    server.log("done")
    assert server.run(4).status == "active"
    health = server.run(2)
    assert health.status == "possibly_not_exiting"
    assert "1 child process" in health.message


def test_silence_after_completed_progress(server: Server) -> None:
    server.progress(100)
    assert server.run(19).status == "active"
    assert server.run(1).status == "possibly_not_exiting"


def test_busy_job_without_progress(server: Server) -> None:
    server.progress(1)
    server.now += timedelta(minutes=1)
    server.progress(2)
    for _ in range(29):
        health = server.run(1, busy=LEADER)
        server.progress(2)  # A heartbeat with the same count is not progress.
    assert health.status == "active"
    health = server.run(1, busy=LEADER)
    assert health.status == "possibly_stalled"
    assert "training 2/100" in health.message
    server.progress(3)
    assert server.run(1, busy=LEADER).status == "active"


def test_outgrown_progress_total_is_log_activity(server: Server) -> None:
    server.progress(95, total=100)
    for current in range(105, 140):
        server.progress(current, total=100)
        health = server.run(1, busy=LEADER)
    assert health.status == "active"


def test_slow_progress_and_unreported_work_are_not_stalls(server: Server) -> None:
    server.progress(1)
    server.run(20, busy=LEADER)
    server.progress(2)
    # Reports arrive every 20 minutes, so the limit is 100 minutes.
    assert server.run(99, busy=LEADER).status == "active"
    server.log("evaluating")
    assert server.run(20, busy=LEADER).status == "active"


def test_waiting_checkpoint_is_not_a_stall(server: Server) -> None:
    server.log("Checkpoint not saved: No space left on device: /data/latest.pt")
    health = server.run(60)
    assert health.status == "waiting_for_space"
    server.log("Checkpoint saved after waiting for space: /data/latest.pt")
    assert server.run(1).status == "active"


def test_quota_retries_are_waiting_even_while_writing(server: Server) -> None:
    for _ in range(30):
        server.log("Checkpoint not saved: Disc quota exceeded: /data/latest.pt")
        health = server.run(1, busy=LEADER)
        assert health.status == "waiting_for_space"
    # A helper copy without the final message still recovers through CPU use.
    assert server.run(3, busy=LEADER).status == "active"


def test_low_output_disk_explains_silence(server: Server) -> None:
    server.disks["run"] = OutputDiskStatus(
        directory="/data", min_free_mib=10, required_mib=10, free_bytes=0, status="low"
    )
    assert server.run(5, busy=LEADER).status == "active"
    assert server.run(20).status == "waiting_for_space"


def test_worker_restart_measures_silence_again(server: Server) -> None:
    server.log("old")
    assert server.run(30).status == "possibly_stalled"
    server.restart_worker()
    assert server.observe().status == "unknown"
    assert server.run(19).status == "unknown"
    assert server.run(1).status == "possibly_stalled"


@pytest.mark.parametrize("change", ["boot", "pid", "procfs", "launch"])
def test_missing_process_identity_never_reports_a_stall(server: Server, change: str) -> None:
    if change == "boot":
        (server.proc / "sys/kernel/random/boot_id").write_text("later\n")
    elif change == "pid":
        server.process(LEADER, start=99)
    elif change == "procfs":
        shutil.rmtree(server.proc)
    else:
        launch = LaunchInfo(pid=LEADER, started_at=START)
        server.records = [record().model_copy(update={"launch": launch})]
    server.log("old")
    assert server.run(60).status == "unknown"


def test_observations_are_cached_between_intervals(server: Server, monkeypatch) -> None:
    server.observe()
    server.now += timedelta(seconds=30)
    monkeypatch.setattr(
        "gpuops.worker.health.scan_processes", lambda _: pytest.fail("scanned too early")
    )
    assert server.observe().observed_at == START
    assert server.observer.observe([], {}) == {}


@pytest.mark.parametrize(
    "line",
    [
        "GPUOPS_PROGRESS nonsense",
        "GPUOPS_PROGRESS []",
        'GPUOPS_PROGRESS {"phase":"x","current":1,"total":2,"timestamp":NaN}',
        'GPUOPS_PROGRESS {"phase":"x","current":true,"total":2,"timestamp":1}',
        'GPUOPS_PROGRESS {"phase":"x","current":1,"total":2,"timestamp":1}',
    ],
)
def test_invalid_progress_is_ignored(server: Server, line: str) -> None:
    server.log(line)
    health = server.observe()
    assert health.status == "active"
    assert "Progress is not reported" in health.message


# Saved changes


def history(server: Server) -> list[str]:
    return [item.status for item in read_health_history(server.runs / "run")]


def test_history_keeps_a_recovered_anomaly(server: Server, monkeypatch) -> None:
    writes = []

    def write_file(path: Path, *args, **kwargs) -> None:
        writes.append(path)
        atomic_write_bytes(path, *args, **kwargs)

    monkeypatch.setattr("gpuops.worker.health.atomic_write_bytes", write_file)
    server.log("loading")
    server.run(19)
    assert writes == [] and history(server) == []
    server.run(30)
    server.log("step")
    server.run(10)
    path = server.runs / "run/health.json"
    assert writes == [path, path]  # Only changes are written, not every sample.
    stalled, recovered = read_health_history(path.parent)
    assert (stalled.status, stalled.observed_at) == (
        "possibly_stalled",
        START + timedelta(minutes=20),
    )
    assert "20 minutes" in stalled.message
    assert (recovered.status, recovered.observed_at) == ("active", START + timedelta(minutes=50))
    assert set(json.loads(path.read_text())[0]) == {"status", "message", "observed_at"}


def test_history_records_a_switch_and_keeps_the_latest_eight(server: Server) -> None:
    server.log("loading")
    server.disks["run"] = OutputDiskStatus(
        directory="/data", min_free_mib=10, required_mib=10, free_bytes=0, status="low"
    )
    server.run(25)
    server.disks.clear()
    server.run(1)
    assert history(server) == ["waiting_for_space", "possibly_stalled"]
    for _ in range(5):
        server.run(1)
        server.log("step")
        server.run(20)
    assert history(server) == ["active", "possibly_stalled"] * 4


def test_worker_restart_is_not_a_recovery(server: Server) -> None:
    server.process(101, parent=LEADER)
    server.run(1)
    server.exit(LEADER)
    assert server.run(6).status == "possibly_not_exiting"
    server.restart_worker()
    # The new Worker first reports the remaining child as active.
    assert server.observe().status == "active"
    assert server.run(10).status == "possibly_not_exiting"
    assert history(server) == ["possibly_not_exiting"]
    server.restart_worker()
    server.run(2, busy=101)
    assert history(server) == ["possibly_not_exiting", "active"]


def test_failed_history_write_is_retried_without_affecting_health(
    server: Server, monkeypatch, caplog
) -> None:
    full = Mock(side_effect=OSError(errno.ENOSPC, "No space left on device"))
    with monkeypatch.context() as patch:
        patch.setattr("gpuops.worker.health.atomic_write_bytes", full)
        server.log("Checkpoint not saved: No space left on device: /data/latest.pt")
        assert server.run(5).status == "waiting_for_space"
    assert history(server) == [] and len(caplog.records) == 1
    server.run(1)
    assert history(server) == ["waiting_for_space"]
    assert read_health_history(server.runs / "run")[0].observed_at == START


@pytest.mark.parametrize("content", [None, "", "{bad", '[{"status": "new"}]'])
def test_unreadable_history_is_ignored_and_replaced(server: Server, content) -> None:
    if content is not None:
        (server.runs / "run/health.json").write_text(content)
    assert history(server) == []
    server.log("old")
    server.run(20)
    assert history(server) == ["possibly_stalled"]


# Declared results


def observe_jobs(records: list[JobRecord], health: dict | None) -> dict:
    return observation.observe_jobs(records, health, Path("/nonexistent"))


def result(job: JobRecord) -> dict:
    return observe_jobs([job], {})["run"]["result"]


def write(path: Path, offset: float) -> None:
    path.write_text("{}")
    modified = int(START.timestamp()) * 10**9 + round(offset * 10**9)
    os.utime(path, ns=(modified, modified))


@pytest.mark.parametrize(
    ("status", "offset", "expected"),
    [
        (JobStatus.RUNNING, None, "pending"),
        (JobStatus.RUNNING, -60, "pending"),
        (JobStatus.RUNNING, 60, "updated"),
        (JobStatus.SUCCEEDED, None, "missing"),
        (JobStatus.SUCCEEDED, -60, "stale"),
        (JobStatus.SUCCEEDED, 60, "updated"),
        (JobStatus.FAILED, 60, "updated"),
        # The job runs from START until one hour later.
        (JobStatus.SUCCEEDED, -0.000001, "stale"),
        (JobStatus.RUNNING, -0.000001, "pending"),
        (JobStatus.SUCCEEDED, 0, "updated"),
        (JobStatus.SUCCEEDED, 3600, "updated"),
        (JobStatus.SUCCEEDED, 3600.000001, "changed_after_finish"),
        (JobStatus.CANCELLED, 7200, "changed_after_finish"),
    ],
)
def test_result_file_status(tmp_path, status, offset, expected) -> None:
    if offset is not None:
        write(tmp_path / "metrics.json", offset)
    value = result(
        record(status=status, result_path="metrics.json", working_directory=str(tmp_path))
    )
    assert value["status"] == expected
    assert value["path"] == str(tmp_path / "metrics.json")
    assert value["size_bytes"] == (None if offset is None else 2)
    assert (value["modified_at"] is None) == (offset is None)


def test_earlier_time_in_the_starting_second_is_not_an_update(tmp_path) -> None:
    job = record(status=JobStatus.SUCCEEDED, result_path=str(tmp_path / "metrics.json"))
    assert job.launch is not None
    started = START + timedelta(milliseconds=700)
    job = job.model_copy(update={"launch": job.launch.model_copy(update={"started_at": started})})
    write(tmp_path / "metrics.json", 0.699999)
    assert result(job)["status"] == "stale"
    # A filesystem with whole seconds cannot show a write at 0.8 seconds.
    write(tmp_path / "metrics.json", 0)
    assert result(job)["status"] == "stale"
    write(tmp_path / "metrics.json", 0.7)
    assert result(job)["status"] == "updated"


def test_second_round_reusing_the_file_is_not_credited_to_the_first(tmp_path) -> None:
    path = tmp_path / "metrics.json"
    first = record(status=JobStatus.SUCCEEDED, result_path=str(path))
    write(path, 1800)
    assert result(first)["status"] == "updated"
    second = JobRecord.model_validate(
        {
            **first.model_dump(),
            "run_id": "second",
            "launch": {**first.launch.model_dump(), "started_at": START + timedelta(hours=2)},
            "finished_at": START + timedelta(hours=3),
        }
    )
    assert observe_jobs([second], {})["second"]["result"]["status"] == "stale"
    write(path, 9000)
    values = observe_jobs([first, second], {})
    assert values["run"]["result"]["status"] == "changed_after_finish"
    assert "Do not attribute" in values["run"]["result"]["message"]
    assert values["second"]["result"]["status"] == "updated"


def test_result_of_a_job_that_never_started(tmp_path) -> None:
    write(tmp_path / "old.json", 60)
    path = str(tmp_path / "old.json")
    cancelled = record(status=JobStatus.CANCELLED, launched=False, result_path=path)
    assert result(cancelled)["status"] == "not_run"
    queued = JobRecord(run_id="run", spec=cancelled.spec)
    assert result(queued)["status"] == "pending"


def test_result_directory_uses_its_entries(tmp_path) -> None:
    job = record(status=JobStatus.SUCCEEDED, result_path=str(tmp_path))
    assert result(job)["status"] == "missing"
    write(tmp_path / "old.csv", -60)
    assert result(job)["status"] == "stale"
    write(tmp_path / "new.csv", 60)
    value = result(job)
    assert value["status"] == "updated"
    assert value["size_bytes"] is None


def test_directory_with_too_many_entries_is_not_judged(tmp_path) -> None:
    job = record(status=JobStatus.SUCCEEDED, result_path=str(tmp_path))
    for index in range(1000):
        write(tmp_path / str(index), 60)
    assert result(job)["status"] == "updated"
    write(tmp_path / "1000", 7200)
    value = result(job)
    assert value["status"] == "unavailable" and value["modified_at"] is None
    assert "more than 1000 entries" in value["message"]


@pytest.mark.parametrize("path", ["", " ", "~/metrics.json", "bad\x00path", "/dev/null"])
def test_unusable_result_path(path: str) -> None:
    assert result(record(result_path=path))["status"] == "unavailable"


def test_stalled_path_does_not_block_or_hide_other_results(tmp_path, monkeypatch) -> None:
    script = tmp_path / "path_probe.py"
    script.write_text(
        "import json, sys, time\n"
        "for path in json.load(sys.stdin):\n"
        "    if path == '/z': time.sleep(30)\n"
        "    value = {'modified_ns': None, 'size_bytes': None}\n"
        "    print(json.dumps([path, value]), flush=True)\n"
    )
    monkeypatch.setattr(observation, "__file__", str(tmp_path / "observation.py"))
    monkeypatch.setattr(observation, "PROBE_TIMEOUT_SECONDS", 1.0)
    fast = record(status=JobStatus.SUCCEEDED, result_path="/a")
    slow = fast.model_copy(
        update={
            "run_id": "slow",
            "spec": fast.spec.model_copy(update={"metadata": {"result_path": "/z"}}),
        }
    )
    later = fast.model_copy(
        update={
            "run_id": "later",
            "spec": fast.spec.model_copy(update={"metadata": {"result_path": "/zz"}}),
        }
    )
    monkeypatch.setattr(observation, "RECAP_PROBE_BATCH", 2)
    values = observation.observe_jobs([slow, fast, later], None, tmp_path, batch_paths=True)
    assert values["run"]["result"]["status"] == "missing"
    assert values["later"]["result"]["status"] == "missing"
    assert values["slow"]["result"]["status"] == "unavailable"
    assert "in time" in values["slow"]["result"]["message"]


def test_probe_failure_keeps_the_rest_of_the_query(tmp_path, monkeypatch) -> None:
    sample = JobHealth(status="active", message="Recent activity.").model_dump(mode="json")
    rpc = running_rpc(tmp_path, {"job_health": {"run": sample}})

    def check(reason: str) -> None:
        watched = rpc.watch({"run_ids": ["run"]})
        assert watched["jobs"]["run"]["run_id"] == "run"
        values = watched["observations"]["run"]
        assert values["health"]["status"] == "active"
        assert values["result"]["status"] == "unavailable"
        assert reason in values["result"]["message"]
        shown = rpc.show({"run_id": "run", "explain": True})
        assert shown["explanation"]["details"]["observation"] == values
        assert shown["explanation"]["next_action"] == "inspect_logs"

    # The script is missing here, so the process exits without an answer.
    with monkeypatch.context() as patch:
        patch.setattr(observation, "__file__", str(tmp_path / "observation.py"))
        check("stopped early")
    error = BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
    monkeypatch.setattr(observation.subprocess, "Popen", Mock(side_effect=error))
    check("could not start (Resource temporarily unavailable)")


def test_observation_omits_what_does_not_apply(monkeypatch) -> None:
    monkeypatch.setattr(observation.subprocess, "Popen", lambda *a, **k: pytest.fail("probed"))
    assert observe_jobs([record(status=JobStatus.SUCCEEDED)], {}) == {}
    missing = observe_jobs([record()], {})["run"]
    assert missing["health"]["status"] == "unknown" and "result" not in missing
    assert observe_jobs([record()], None)["run"]["health"]["status"] == "unknown"


# Integration with the Worker and its queries


def running_rpc(tmp_path: Path, heartbeat: dict) -> WorkerRpc:
    details = {
        "server_id": "gpu01",
        "worker_id": "gpu01:host",
        "release": __version__,
        "pid": 123,
        "status": "running",
        "started_at": START.isoformat(),
        "heartbeat_at": START.isoformat(),
        "iteration": 1,
        "tick_failures": 0,
        "last_tick_error": None,
        **heartbeat,
    }
    status = WorkerProcessStatus(
        WorkerProcessState.RUNNING, ProcessIdentity(123, 456, "boot"), details
    )
    rpc = WorkerRpc(
        tmp_path,
        server_id="gpu01",
        worker_inspector=lambda _: status,
        clock=lambda: START,
    )
    job = record(result_path="metrics.json", working_directory=str(tmp_path))
    rpc.queue.enqueue(job.spec, run_id="run", now=START)
    rpc.queue.jobs_directory.joinpath("run.json").write_text(job.model_dump_json())
    return rpc


@pytest.mark.parametrize(
    ("heartbeat", "expected"),
    [
        ({}, "possibly_stalled"),
        ({"status": "degraded"}, "possibly_stalled"),
        ({"heartbeat_at": (START - timedelta(hours=1)).isoformat()}, "unknown"),
        ({"job_health": None}, "unknown"),
        ({"job_health": {}}, "unknown"),
    ],
)
def test_show_and_watch_return_the_same_observation(tmp_path, heartbeat, expected) -> None:
    sample = JobHealth(status="possibly_stalled", message="Quiet.", observed_at=START)
    published = {"job_health": {"run": sample.model_dump(mode="json")}, **heartbeat}
    rpc = running_rpc(tmp_path, published)
    write(tmp_path / "metrics.json", 60)

    watched = rpc.watch({"run_ids": ["run", "missing"]})["observations"]
    assert list(watched) == ["run"]
    assert watched["run"]["health"]["status"] == expected
    assert set(watched["run"]["health"]) == {
        "status",
        "message",
        "observed_at",
        "last_activity_at",
    }
    assert watched["run"]["result"]["status"] == "updated"
    assert json.loads(json.dumps(watched)) == watched

    shown = rpc.show({"run_id": "run", "explain": True})
    assert shown["explanation"]["details"]["observation"] == watched["run"]
    assert shown["explanation"]["next_action"] == "inspect_logs"
    assert "explanation" not in rpc.show({"run_id": "run"})


def test_result_guidance_waits_for_success_and_checks_freshness(tmp_path, monkeypatch) -> None:
    sample = JobHealth(status="active", message="Training.").model_dump(mode="json")
    rpc = running_rpc(tmp_path, {"job_health": {"run": sample}})
    path = tmp_path / "metrics.json"

    def action() -> str:
        return rpc.show({"run_id": "run", "explain": True})["explanation"]["next_action"]

    assert action() == "wait"
    write(path, 60)
    assert action() == "wait"  # Output from a running job is still provisional.
    rpc.queue.transition("run", JobStatus.SUCCEEDED, now=START + timedelta(hours=1), exit_code=0)
    assert action() == "read_result"
    for offset in (-60, 4000):
        write(path, offset)
        assert action() == "verify_result"
    path.unlink()
    assert action() == "verify_result"
    monkeypatch.setattr(observation, "_probe", lambda paths: {str(path): {"error": "offline"}})
    assert action() == "verify_result"


def test_show_and_watch_return_history_after_the_job_ends(tmp_path) -> None:
    rpc = running_rpc(tmp_path, {})
    job = record(status=JobStatus.SUCCEEDED)
    rpc.queue.jobs_directory.joinpath("run.json").write_text(job.model_dump_json())
    assert rpc.watch({"run_ids": ["run"]})["observations"] == {}
    assert (
        rpc.show({"run_id": "run", "explain": True})["explanation"]["next_action"] == "inspect_logs"
    )
    events = [
        {"status": status, "message": "Seen.", "observed_at": "2026-12-01T08:20:00Z"}
        for status in ("possibly_stalled", "active")
    ]
    saved = rpc.runs_directory / "run/health.json"
    saved.parent.mkdir()
    saved.write_text(json.dumps(events))
    expected = {"health_history": events}
    assert rpc.watch({"run_ids": ["run"]})["observations"] == {"run": expected}
    shown = rpc.show({"run_id": "run", "explain": True})
    assert shown["explanation"]["details"]["observation"] == expected
    saved.write_text("{bad")
    assert rpc.watch({"run_ids": ["run"]})["observations"] == {}


def test_worker_publishes_health_and_survives_an_observer_error(tmp_path) -> None:
    calls = []

    class Observer:
        def observe(self, running, output_disks):
            calls.append([item.run_id for item in running])
            if len(calls) == 2:
                raise RuntimeError("broken sample")
            return {"run": JobHealth(status="active", message="Recent activity.")}

    queue = QueueStore(tmp_path)
    job = record()
    queue.enqueue(job.spec, run_id="run", now=START)
    queue.jobs_directory.joinpath("run.json").write_text(job.model_dump_json())
    scheduler = SimpleNamespace(server_id="gpu01", worker_id="worker", tick=list)
    launcher = SimpleNamespace(poll=lambda _: None)
    worker = Worker(queue, scheduler, launcher, Observer())  # type: ignore[arg-type]

    first, second = worker.tick(), worker.tick()
    assert calls == [["run"], ["run"]]
    assert first.job_health is not None and first.job_health["run"].status == "active"
    assert second.job_health is None and second.errors == {}
    assert queue.get("run").status == JobStatus.RUNNING
