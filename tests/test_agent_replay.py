"""Offline policy replay. Use pytest -s for per-strategy CLI, RPC and stdout counts."""

import asyncio
import json
import os
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO

import pytest

from gpuops.cli import main
from gpuops.control import RemoteTarget, SubmissionJournal, journal_directory
from gpuops.models import JobRecord, JobSpec, JobStatus, JobSummary
from gpuops.transport import SshWorkerTransport

START = datetime(2026, 1, 1, tzinfo=timezone.utc)


class Replay:
    """Drive the real CLI with synthetic RPC replies and virtual time."""

    def __init__(self):
        self.ids = [f"sample-{i:02d}-20260101T000000Z-trial-{i:04d}" for i in range(12)]
        self.records = {}
        journal = SubmissionJournal(journal_directory())
        for i, run in enumerate(self.ids):
            host = f"gpu0{1 + i % 2}"
            spec = JobSpec(
                id=f"trial-{i}",
                project="example",
                command=["train"],
                working_directory="/example/experiment",
                resources={"host": host},
                metadata={"variant": str(i), "result_path": f"results/{i}/metrics.json"},
            )
            record = JobRecord(run_id=run, spec=spec, created_at=START, updated_at=START)
            journal.create_pending(
                run_id=run,
                target=RemoteTarget(host, f"lab-{host}"),
                request_spec=spec,
                frozen_spec=spec,
                now=START,
            )
            journal.mark_accepted(run, record, now=START)
            self.records[run] = record.model_dump(mode="json")
        self.reset()

    def reset(self, seconds=0):
        self.seconds = seconds
        self.rpcs = 0
        self.output = []

    async def sleep(self, delay):
        if self.deadline is not None and self.seconds + delay >= self.deadline:
            self.seconds = self.deadline
            raise asyncio.TimeoutError
        self.seconds += delay
        assert self.seconds <= 2400, "polling did not stop"

    def record(self, target, run):
        record = self.records[run].copy()
        assert record["spec"]["resources"]["host"] == target.server_id
        if self.seconds >= 2070:
            record.update(
                status="running",
                launch={"pid": 1000, "started_at": (START + timedelta(seconds=2070)).isoformat()},
                allocation={
                    "server_id": target.server_id,
                    "gpu_indices": [self.ids.index(run) // 2],
                    "worker_id": "test",
                    "lease_token": "private",
                    "leased_at": START.isoformat(),
                    "lease_expires_at": (START + timedelta(hours=1)).isoformat(),
                },
            )
        if self.seconds >= 2130 and run == self.ids[0]:
            record.update(
                status="failed",
                exit_code=1,
                finished_at=(START + timedelta(seconds=2130)).isoformat(),
            )
        return record

    async def rpc(self, target, method, params):
        self.rpcs += 1
        if method == "list":
            assert params["summary"]
            records = (
                JobRecord.model_validate(self.record(target, run))
                for run in self.ids
                if self.records[run]["spec"]["resources"]["host"] == target.server_id
            )
            return {
                "jobs": [
                    JobSummary.from_record(job).model_dump(mode="json")
                    for job in records
                    if job.status.value in params["statuses"]
                ]
            }
        if method == "show":
            job = self.record(target, params["run_id"])
            return {
                "job": job,
                "explanation": {
                    "code": job["status"],
                    "message": f"Job is {job['status']}",
                    "observed_at": START.isoformat(),
                    "waiting": False,
                    "details": {},
                },
            }
        if method == "logs":
            return {
                "content": "failed" if self.seconds >= 2130 else f"step {self.seconds}",
                "source": "console",
                "modified_at": self.seconds,
                "sampled_at": self.seconds,
                "utc_offset_seconds": 0,
                "truncated": False,
            }
        assert method == "watch"
        return {"worker": {}, "jobs": {run: self.record(target, run) for run in params["run_ids"]}}

    def cli(self, *args, code=0):
        self.deadline = (
            self.seconds + int(args[args.index("--timeout") + 1]) if "--timeout" in args else None
        )
        with redirect_stdout(StringIO()) as out:
            assert main([*args, "--json"]) == code
        self.output.append(out.getvalue())
        return json.loads(self.output[-1])

    def measure(self, name):
        size = sum(len(line.encode()) for line in self.output)
        counts = dict(commands=len(self.output), rpc=self.rpcs, stdout_bytes=size)
        if os.getenv("GPUOPS_REPLAY_TOKENS") == "1":
            import tiktoken

            encoder = tiktoken.get_encoding("o200k_base")
            counts["tokens"] = sum(len(encoder.encode_ordinary(line)) for line in self.output)
        print(name, counts)
        return size


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    trial = Replay()
    monkeypatch.setattr(SshWorkerTransport, "_rpc", trial.rpc)
    monkeypatch.setattr(asyncio, "sleep", trial.sleep)
    return trial


def test_wait_policy(replay):
    group = replay.ids[:4]
    for _ in range(23):
        pending = replay.cli("wait", *group, "--timeout", "90", "--fail-fast", code=124)
        assert pending["error_code"] == "wait_timeout"
        assert pending["pending_run_ids"] == group
    failed = replay.cli("wait", *group, "--timeout", "90", "--fail-fast", code=1)
    assert failed["error_code"] == "job_unsuccessful" and not failed["all_terminal"]
    size = replay.measure("repeated deadlines")
    assert (len(replay.output), replay.rpcs) == (24, 144)

    replay.reset()
    assert replay.cli("wait", *group, "--fail-fast", code=1) == failed
    assert replay.measure("first failure") < size / 10
    assert (replay.seconds, replay.rpcs) == (2130, 144)


def test_first_transition_cost(replay):
    group = replay.ids[:4]
    for _ in range(19):
        current = replay.cli("wait", *group, "--timeout", "110", code=124)
        if any(job["status"] != "queued" for job in current["jobs"]):
            break
    assert (replay.seconds, replay.rpcs, len(replay.output)) == (2090, 152, 19)
    size = replay.measure("short waits to detect a start")
    replay.reset()
    report = replay.cli("watch", *group, "--until-change")
    assert not report["all_terminal"] and {j["status"] for j in report["jobs"]} == {"running"}
    assert [(j["run_id"], j["status"]) for j in report["jobs"]] == [
        (j["run_id"], j["status"]) for j in current["jobs"]
    ]
    assert all(row["previous_status"] == "queued" for row in report["jobs"])
    assert (replay.seconds, replay.rpcs) == (2070, 140)
    assert replay.measure("first status change") < size / 10


def test_change_keeps_baseline_when_a_host_disconnects(replay, monkeypatch):
    replay.reset(2070)

    async def interrupted(self, target, method, params):
        if target.server_id == "gpu01" and replay.seconds == 2100:
            raise ConnectionError("temporarily offline")
        return await replay.rpc(target, method, params)

    monkeypatch.setattr(SshWorkerTransport, "_rpc", interrupted)
    result = replay.cli("watch", *replay.ids[:2], "--until-change")
    failed, active = result["jobs"]
    assert replay.seconds == 2130 and not result["all_terminal"]
    assert (failed["previous_status"], failed["status"], failed["exit_code"]) == (
        "running",
        "failed",
        1,
    )
    assert "observation_error" not in failed
    assert active["status"] == "running" and "previous_status" not in active


def test_snapshot_cost(replay):
    replay.reset(2070)
    details = [replay.cli("job", run)["job"] for run in replay.ids]
    size = replay.measure("individual reads")
    assert (len(details), replay.rpcs) == (12, 12)
    expected = {j["run_id"]: (j["status"], j["allocation"]["gpu_indices"]) for j in details}
    replay.reset(2070)
    servers = replay.cli("queue")["servers"]
    assert {
        j["run_id"]: (j["status"], j["allocated_gpus"]) for s in servers for j in s["jobs"]
    } == expected
    assert (len(replay.output), replay.rpcs) == (1, 2)
    queue_size = replay.measure("active queue")
    replay.reset(2070)
    rows = replay.cli("watch", *replay.ids)["jobs"]
    assert [(r["run_id"], r["status"], r["allocated_gpus"]) for r in rows] == [
        (j["run_id"], j["status"], j["allocation"]["gpu_indices"]) for j in details
    ]
    assert (len(replay.output), replay.rpcs) == (1, 2)
    assert replay.measure("grouped read") < min(size / 3, queue_size)


def test_terminal_diagnosis_without_periodic_log_reads(replay):
    """Equivalent only when the caller needs the terminal evidence, not live progress."""
    run = replay.ids[0]
    for i in range(10):
        replay.seconds = 2070 + 7 * i
        detail = replay.cli("job", run)
        log = replay.cli("logs", run)
        assert detail["job"]["status"] == ("failed" if i == 9 else "running")
    size = replay.measure("periodic job and logs")
    replay.reset(2070)
    result = replay.cli("wait", run, code=1)
    assert result["error_code"] == "job_unsuccessful"
    assert replay.cli("job", run) == detail
    assert replay.cli("logs", run)["content"] == log["content"]
    assert (len(replay.output), replay.rpcs) == (3, 5)
    assert replay.measure("terminal diagnosis") < size / 4


def test_compare_eight_runs_without_per_run_queries(replay, tmp_path, monkeypatch):
    from gpuops.batches import BatchItem, local_batches
    from gpuops.worker.metrics import save_reports
    from gpuops.worker.rpc import WorkerRpc

    finished = START + timedelta(seconds=5670)
    replay.seconds = 2100
    workers = {}
    items = []
    for number, run in enumerate(replay.ids[:8]):
        name = replay.records[run]["spec"]["resources"]["host"]
        if name not in workers:
            workers[name] = WorkerRpc(tmp_path / name, server_id=name, clock=lambda: finished)
        rpc = workers[name]
        row = replay.record(RemoteTarget(name, "unused"), run)
        row.update(status="succeeded", finished_at=finished.isoformat(), exit_code=0)
        row["allocation"]["gpu_uuids"] = {number // 2: f"GPU-{number // 2}"}
        job = JobRecord.model_validate(row)
        items.append(BatchItem(run_id=run, file="example.json", spec=job.spec))
        rpc.queue.enqueue(job.spec, run_id=run, now=START)
        rpc.queue.transition(run, JobStatus.LEASED, allocation=job.allocation, now=START)
        rpc.queue.transition(run, JobStatus.STARTING, now=START)
        rpc.queue.transition(run, JobStatus.RUNNING, launch=job.launch, now=job.launch.started_at)
        rpc.queue.transition(run, job.status, exit_code=0, now=finished)
        (rpc.runs_directory / run).mkdir(parents=True)
        folder = rpc.logs_directory / run
        folder.mkdir()
        report = {
            "phase": "train",
            "flops": (number + 1) * 1e16,
            "elapsed_seconds": 3600,
            "timestamp": finished.timestamp(),
            "precision": "bf16",
        }
        (folder / "console.log").write_text("GPUOPS_COMPUTE " + json.dumps(report))
        save_reports(
            job,
            rpc.runs_directory,
            rpc.logs_directory,
            lambda index=number // 2: {f"GPU-{index}": "GeForce RTX 3090"},
        )
    local_batches().append("compare", items)

    async def dispatch(self, target, method, params):
        replay.rpcs += 1
        return getattr(workers[target.server_id], method)(params)

    monkeypatch.setattr(SshWorkerTransport, "_rpc", dispatch)
    for worker in workers.values():
        monkeypatch.setattr(worker, "_read_console", None)
    expected = [
        replay.cli("job", item.run_id)["explanation"]["details"]["compute"]["phases"]
        for item in items
    ]
    size = replay.measure("individual metrics")
    assert replay.rpcs == 8
    replay.reset()
    batch = replay.cli("batch", "compare", "--metrics")
    assert replay.rpcs == 2
    assert [r["metrics"]["compute"]["phases"] for r in batch["jobs"]] == expected
    assert all(r["metrics"]["job_gpu_hours"] == 1 for r in batch["jobs"])
    assert replay.measure("batch metrics") < size
    ordinary = replay.cli("batch", "compare")
    assert all("metrics" not in row for row in ordinary["jobs"])
    assert replay.cli("batch", "list", "--metrics", code=2)["error_code"] == "invalid_argument"
