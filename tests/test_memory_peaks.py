from datetime import datetime, timedelta, timezone

import pytest

from gpuops.core.resources import GpuGroupMemory, GpuResource, ServerResourceSnapshot
from gpuops.models import Allocation, JobRecord, JobSpec, JobStatus, LaunchInfo
from gpuops.worker import memory
from gpuops.worker.rpc import WorkerRpc

START = datetime(2026, 12, 1, tzinfo=timezone.utc)


def at(seconds):
    return START + timedelta(seconds=seconds)


def job(pid=10):
    return JobRecord(
        run_id=f"run-{pid}",
        status=JobStatus.RUNNING,
        spec=JobSpec(
            id="training",
            project="test",
            command=["train"],
            working_directory="/work",
            resources={"host": "gpu01", "gpu_count": 2},
        ),
        launch=LaunchInfo(
            started_at=START, pid=pid, start_ticks=12, boot_id="boot", external_id="receipt"
        ),
        allocation=Allocation(
            server_id="gpu01",
            gpu_indices=[0, 1],
            gpu_uuids={0: "A", 1: "B"},
            worker_id="worker",
            lease_token="token",
            leased_at=START,
            lease_expires_at=at(60),
        ),
    )


def snapshot(seconds, mib=200):
    def card(index, uuid, usage):
        return GpuResource(
            index=index,
            uuid=uuid,
            memory_used_mib=5000,
            idle=False,
            sampled_at=at(seconds),
            group_memory=[
                GpuGroupMemory(pgid=pid, leader_start_ticks=12, boot_id="boot", memory_mib=amount)
                for pid, amount in ((10, usage), (20, 500), (30, 900))
            ],
        )

    return ServerResourceSnapshot(
        server_id="gpu01", sampled_at=at(seconds), gpus=[card(0, "B", 100), card(1, "A", mib)]
    )


def test_peaks_separate_sharing_jobs_use_uuid_and_survive_restart(tmp_path):
    first, second = job(), job(20)
    observer = memory.MemoryObserver(tmp_path)
    assert memory.memory_peaks(tmp_path, first, at(1)) == []
    for record in (first, second):
        (tmp_path / record.run_id).mkdir()
    for seconds, mib in [(5, 300), (5, 400), (3, 500), (10, 600)]:
        observer.observe([first, second], snapshot(seconds, mib), [])
    memory.MemoryObserver(tmp_path).observe([first, second], snapshot(30, 400), [])
    ended = first.model_copy(update={"finished_at": at(42), "status": JobStatus.SUCCEEDED})
    expected = [
        {"gpu_index": 0, "observed_peak_mib": 600, "samples": 3, "max_gap_seconds": 20},
        {"gpu_index": 1, "observed_peak_mib": 100, "samples": 3, "max_gap_seconds": 20},
    ]
    assert memory.memory_peaks(tmp_path, ended, at(900)) == expected
    rpc = WorkerRpc(tmp_path / "worker", server_id="gpu01", clock=lambda: at(900))
    rpc.runs_directory = tmp_path
    rpc.queue.enqueue(first.spec, run_id=first.run_id, now=START)
    rpc.queue.transition(first.run_id, JobStatus.LEASED, allocation=first.allocation, now=START)
    rpc.queue.transition(first.run_id, JobStatus.STARTING, now=START)
    rpc.queue.transition(first.run_id, JobStatus.RUNNING, launch=first.launch, now=START)
    rpc.queue.transition(first.run_id, JobStatus.SUCCEEDED, now=at(42), exit_code=0)
    result = rpc.show({"run_id": first.run_id, "explain": True})["explanation"]["details"]
    assert result["memory_peaks"] == expected
    assert "failure" not in result
    assert memory.memory_peaks(tmp_path, second, at(70))[0] == {
        "gpu_index": 0,
        "observed_peak_mib": 500,
        "samples": 3,
        "max_gap_seconds": 40,
    }


@pytest.mark.parametrize(
    "case", ["boot", "ticks", "pid", "partial", "stale", "error", "overshoot", "before", "missing"]
)
def test_unknown_usage_never_becomes_an_attributed_zero(case, tmp_path):
    record = job()
    (tmp_path / record.run_id).mkdir()
    sample = snapshot(-5 if case == "before" else 5)
    gpu = sample.gpus[1]
    group = gpu.group_memory[0]
    raw = []
    if case == "boot":
        group.boot_id = "different"
    elif case == "ticks":
        group.leader_start_ticks += 1
    elif case == "pid":
        group.pgid += 1
    elif case == "partial":
        raw = [{"uuid": "A", "processes": [{"pgrp": 10, "gpu_memory_usage": None}]}]
    elif case == "stale":
        sample = sample.with_fresh_gpus(at(30), 15)
    elif case == "error":
        gpu.error = "unavailable"
    elif case == "overshoot":
        group.memory_mib = 6000
    elif case == "missing":
        gpu.group_memory = []
    memory.MemoryObserver(tmp_path).observe([record], sample, raw)
    assert memory.memory_peaks(tmp_path, record, at(40))[0] == {
        "gpu_index": 0,
        "observed_peak_mib": None,
        "samples": 0,
        "max_gap_seconds": 40,
    }


def test_failed_write_retries_without_counting_the_same_sample_twice(tmp_path, monkeypatch):
    record = job()
    observer = memory.MemoryObserver(tmp_path)
    folder = tmp_path / record.run_id
    folder.mkdir()
    path = folder / "memory.json"
    path.write_text("broken")
    assert memory.memory_peaks(tmp_path, record, at(10)) == []

    def full(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as scoped:
        scoped.setattr(memory, "atomic_write_bytes", full)
        observer.observe([record], snapshot(5), [])
    observer.observe([record], snapshot(5), [])
    assert memory.memory_peaks(tmp_path, record, at(15))[0]["samples"] == 1
    observer.observe([], snapshot(16), [])
    assert not observer.runs and not observer.unsaved


def test_separate_rank_groups_require_an_unbroken_chain_to_the_real_launcher(tmp_path):
    proc = tmp_path / "proc"
    (proc / "sys/kernel/random").mkdir(parents=True)
    (proc / "sys/kernel/random/boot_id").write_text("boot")

    def process(pid, parent, started):
        (proc / str(pid)).mkdir(exist_ok=True)
        (proc / str(pid) / "stat").write_text(
            f"{pid} (rank child) S {parent} {pid} {pid} " + "0 " * 15 + str(started)
        )

    process(10, 1, 12)
    process(11, 10, 13)
    process(40, 11, 14)
    process(50, 11, 15)
    process(20, 1, 12)
    record = job()
    (tmp_path / record.run_id).mkdir()
    observer = memory.MemoryObserver(tmp_path, proc_root=proc)

    def sample(second):
        snap = snapshot(second)
        for gpu in snap.gpus:
            first = gpu.group_memory.pop(0)
            gpu.group_memory.append(first.model_copy(update={"pgid": 40, "leader_start_ticks": 14}))
            if gpu.uuid == "A":
                gpu.group_memory.append(
                    first.model_copy(update={"pgid": 50, "leader_start_ticks": 15})
                )
        observer.observe([record], snap, [])
        return memory.memory_peaks(tmp_path, record, at(second))

    cards = sample(5)
    assert [(c["observed_peak_mib"], c["samples"]) for c in cards] == [(400, 1), (100, 1)]
    process(10, 1, 11)  # launcher PID reused
    assert [c["samples"] for c in sample(10)] == [1, 1]
    process(10, 1, 12)
    process(40, 11, 15)  # rank leader no longer matches the sample
    assert [c["samples"] for c in sample(15)] == [2, 1]
    (proc / "11" / "stat").unlink()
    assert [c["samples"] for c in sample(20)] == [2, 1]
