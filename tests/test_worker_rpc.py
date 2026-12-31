from __future__ import annotations

import json
import os
import stat
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpuops import __version__
from gpuops.core import output_disk
from gpuops.core.resources import GpuResource, ServerResourceSnapshot
from gpuops.models import JobSpec, JobStatus, LaunchInfo
from gpuops.worker.app import LOG_BUDGET_BYTES, STATE_BUDGET_BYTES
from gpuops.worker.rpc import (
    DEFAULT_LOG_BUDGET_BYTES,
    DEFAULT_TOTAL_BUDGET_BYTES,
    RPC_API_VERSION,
    WorkerRpc,
)
from gpuops.worker.runtime import (
    ProcessIdentity,
    WorkerHeartbeat,
    inspect_worker,
    write_heartbeat,
    write_process_identity,
)
from gpuops.worker.sampling import CachedGpuProbe

NOW = datetime(2026, 9, 20, 10, 0, tzinfo=timezone.utc)


def job_spec(*, job_id: str = "train", host: str = "gpu01") -> dict:
    return {
        "api_version": "gpuops/v1",
        "id": job_id,
        "project": "rpc-tests",
        "command": ["python", "train.py", "--seed", "42"],
        "working_directory": "/data/researcher/project",
        "resources": {"host": host, "gpu_count": 1},
    }


def envelope(method: str, params: dict | None = None, *, request_id: str = "request-1") -> dict:
    return {
        "api_version": RPC_API_VERSION,
        "release": __version__,
        "method": method,
        "params": params or {},
        "request_id": request_id,
    }


def submit(rpc: WorkerRpc, run_id: str = "run-001", *, spec: dict | None = None) -> dict:
    rpc.readiness_probe = lambda: (True, "ready")
    return rpc.handle(envelope("submit", {"run_id": run_id, "job_spec": spec or job_spec()}))


def gpu(index: int, *, idle: bool = True, free_mib: int = 24000) -> GpuResource:
    total_mib = 24576
    return GpuResource(
        index=index,
        uuid=f"GPU-{index}",
        memory_total_mib=total_mib,
        memory_used_mib=total_mib - free_mib,
        utilization_percent=0 if idle else 80,
        process_count=0 if idle else 1,
        idle=idle,
    )


def gpu_snapshot(*gpus: GpuResource, healthy: bool = True) -> ServerResourceSnapshot:
    return ServerResourceSnapshot(
        server_id="gpu01",
        sampled_at=NOW,
        healthy=healthy,
        error=None if healthy else "GPU probe failed",
        gpus=list(gpus),
    )


class ExplanationProbe:
    def __init__(
        self,
        value: ServerResourceSnapshot | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.value = value
        self.error = error
        self.calls = 0

    def snapshot(self) -> ServerResourceSnapshot:
        self.calls += 1
        if self.error is not None:
            raise self.error
        assert self.value is not None
        return self.value


def explaining_rpc(tmp_path, probe: ExplanationProbe, *, ready=True, reason="ready") -> WorkerRpc:
    return WorkerRpc(
        tmp_path,
        server_id="gpu01",
        clock=lambda: NOW,
        readiness_probe=lambda: (ready, reason),
        resource_probe=probe,
    )


def unprobed_rpc(tmp_path) -> WorkerRpc:
    """Fail if an explanation consults the Worker or the GPUs."""
    rpc = explaining_rpc(tmp_path, ExplanationProbe(error=AssertionError("unexpected GPU probe")))
    rpc.readiness_probe = Mock(side_effect=AssertionError("unexpected readiness check"))
    return rpc


def explain(rpc: WorkerRpc, run_id: str) -> dict:
    response = rpc.handle(envelope("show", {"run_id": run_id, "explain": True}))
    assert response["ok"] is True
    return response["result"]["explanation"]


def test_initializes_private_state_layout_and_default_budgets(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")

    assert rpc.queue.root == tmp_path / "queue"
    assert rpc.runs_directory == tmp_path / "runs"
    assert rpc.logs_directory == tmp_path / "logs"
    assert rpc.storage.total_budget_bytes == DEFAULT_TOTAL_BUDGET_BYTES
    assert rpc.storage.log_budget_bytes == DEFAULT_LOG_BUDGET_BYTES
    assert DEFAULT_TOTAL_BUDGET_BYTES == STATE_BUDGET_BYTES
    assert DEFAULT_LOG_BUDGET_BYTES == LOG_BUDGET_BYTES
    assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o700
    assert stat.S_IMODE(rpc.queue.root.stat().st_mode) == 0o700
    assert stat.S_IMODE(rpc.runs_directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(rpc.logs_directory.stat().st_mode) == 0o700


def test_default_explanation_probe_reads_shared_worker_cache(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01", clock=lambda: NOW)

    assert isinstance(rpc.resource_probe, CachedGpuProbe)
    assert rpc.resource_probe.cache_path == tmp_path / "gpu-sample.json"
    assert rpc.resource_probe.server_id == "gpu01"


def test_submit_is_durable_and_idempotent(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")

    first = submit(rpc)
    second = submit(rpc)

    assert first["ok"] is True
    assert first["request_id"] == "request-1"
    assert first["result"]["durable"] is True
    assert first["result"]["job"]["run_id"] == "run-001"
    assert second["result"]["job"] == first["result"]["job"]
    assert len(rpc.queue.list()) == 1
    json.dumps(first)
    saved = json.loads((rpc.queue.jobs_directory / "run-001.json").read_text())
    assert "output_disk_at_submission" not in saved
    assert "output_disk" not in saved["spec"]["resources"]


@pytest.mark.parametrize(
    "path,mib",
    [("relative", 10), ("/bad\0path", 10), ("/data", 0), ("/data", True), ("/data", 1.5)],
)
def test_output_disk_requires_absolute_directory_and_positive_integer(path, mib):
    spec = job_spec()
    spec["resources"]["output_disk"] = {"directory": path, "min_free_mib": mib}
    with pytest.raises(ValueError, match="output_disk"):
        JobSpec.model_validate(spec)


def test_submission_preserves_disk_snapshot_but_explanation_tracks_live_space(
    tmp_path, monkeypatch
):
    directory = tmp_path / "outputs"
    spec = job_spec()
    spec["resources"]["output_disk"] = {"directory": str(directory), "min_free_mib": 16}
    rpc = WorkerRpc(
        tmp_path / "worker",
        server_id="gpu01",
        resource_probe=ExplanationProbe(gpu_snapshot(gpu(0))),
        clock=lambda: NOW,
    )
    original = submit(rpc, spec=spec)["result"]["job"]
    assert original["output_disk_at_submission"]["status"] == "unavailable"
    assert original["status"] == "queued"

    def explain():
        return rpc.show({"run_id": "run-001", "explain": True})["explanation"]

    assert explain()["code"] == "output_disk_unavailable"
    assert explain()["next_action"] == "check_output_directory"
    directory.touch()
    assert explain()["code"] == "output_disk_unavailable"
    directory.unlink()
    directory.mkdir()
    space = SimpleNamespace(free=0)
    monkeypatch.setattr(output_disk, "shutil", SimpleNamespace(disk_usage=lambda _: space))
    low = explain()
    assert low["code"] == "insufficient_output_space" and low["next_action"] == "free_disk_space"
    assert low["details"]["output_disk"]["free_bytes"] == 0
    assert low["details"]["output_disk"]["required_mib"] == 16
    space.free = 16 * output_disk.MIB
    assert explain()["details"]["output_disk"]["status"] == "ready"
    assert submit(rpc, spec=spec)["result"]["job"] == original
    assert len(rpc.queue.list()) == 1


def test_inaccessible_output_is_not_reported_as_zero_space(tmp_path, monkeypatch):
    spec = job_spec()
    spec["resources"]["output_disk"] = {"directory": str(tmp_path), "min_free_mib": 1}
    rpc = WorkerRpc(tmp_path / "worker", server_id="gpu01")
    monkeypatch.setattr(
        output_disk, "os", SimpleNamespace(stat=os.stat, access=lambda *_: False, W_OK=2, X_OK=1)
    )
    job = submit(rpc, spec=spec)["result"]["job"]
    check = job["output_disk_at_submission"]
    assert check["status"] == "unavailable" and check["free_bytes"] is None
    assert "not writable" in check["error"]


def test_submit_rejects_removed_tracking_field(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")
    spec = {**job_spec(), "tracking": {"output_directory": "/legacy/output"}}

    response = submit(rpc, spec=spec)

    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_params"
    assert response["error"]["details"]["errors"][0]["location"] == ["tracking"]
    assert rpc.queue.list() == []


def test_submit_rejects_unknown_job_email_policy(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")
    spec = {**job_spec(), "metadata": {"gpuops.email": "disabled"}}

    response = submit(rpc, spec=spec)

    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_params"
    assert "gpuops.email" in response["error"]["message"]
    assert rpc.queue.list() == []


def test_submit_retry_accepts_inferred_gpu_count(
    tmp_path,
) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")
    spec = JobSpec.model_validate(
        {
            **job_spec(),
            "resources": {"host": "gpu01", "gpu_count": 2, "gpus": [3, 1]},
        }
    )
    existing = rpc.queue.enqueue(spec, run_id="gpu-count-retry")
    retry_payload = spec.model_dump(mode="json")
    del retry_payload["resources"]["gpu_count"]

    response = rpc.handle(
        envelope(
            "submit",
            {"run_id": "gpu-count-retry", "job_spec": retry_payload},
        )
    )

    assert response["ok"] is True
    assert response["result"]["job"] == existing.model_dump(mode="json")
    assert len(rpc.queue.list()) == 1


@pytest.mark.parametrize("host", ["auto", "gpu02"])
def test_submit_requires_job_host_to_match_worker(tmp_path, host) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")

    response = submit(rpc, spec=job_spec(host=host))

    assert response["ok"] is False
    assert response["error"]["code"] == "host_mismatch"
    assert rpc.queue.list() == []


def test_submit_rejects_run_id_reuse_with_different_spec(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")
    assert submit(rpc)["ok"] is True

    response = submit(rpc, spec=job_spec(job_id="different"))

    assert response["ok"] is False
    assert response["error"]["code"] == "run_id_conflict"
    assert rpc.queue.get("run-001").spec.id == "train"


def test_list_and_show_return_json_job_records(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")
    submit(rpc, "run-normal")
    submit(rpc, "run-high", spec={**job_spec(job_id="high"), "schedule": {"priority": "high"}})

    listed = rpc.handle(envelope("list", {"statuses": ["queued"]}))
    shown = rpc.handle(envelope("show", {"run_id": "run-high"}))
    shown_without_explanation = rpc.handle(
        envelope("show", {"run_id": "run-high", "explain": False})
    )

    assert listed["ok"] is True
    assert listed["result"]["count"] == 2
    assert [job["run_id"] for job in listed["result"]["jobs"]] == [
        "run-high",
        "run-normal",
    ]
    assert shown["result"]["job"]["spec"]["id"] == "high"
    assert set(shown["result"]) == {"job"}
    assert shown["result"]["job"]["exit_code"] is None
    assert shown["result"]["job"]["launch_error"] is None
    assert shown_without_explanation["result"] == shown["result"]
    json.dumps(listed)
    json.dumps(shown)


@pytest.mark.parametrize("method", ["show", "cancel"])
def test_unknown_job_returns_defined_error(tmp_path, method) -> None:
    response = WorkerRpc(tmp_path, server_id="gpu01").handle(
        envelope(method, {"run_id": "missing"})
    )

    assert response["ok"] is False
    assert response["error"]["code"] == "job_not_found"


def test_show_explains_schedule_windows_without_readiness_or_gpu_probe(tmp_path) -> None:
    rpc = unprobed_rpc(tmp_path)
    future = JobSpec.model_validate(
        {
            **job_spec(job_id="future"),
            "schedule": {"not_before": NOW + timedelta(hours=1)},
        }
    )
    impossible = JobSpec.model_validate(
        {
            **job_spec(job_id="deadline"),
            "schedule": {
                "expected_duration": "2h",
                "deadline": NOW + timedelta(hours=1),
            },
        }
    )
    rpc.queue.enqueue(future, run_id="future-run", now=NOW)
    rpc.queue.enqueue(impossible, run_id="deadline-run", now=NOW)
    rpc.queue.enqueue(
        JobSpec.model_validate(job_spec(job_id="other-host", host="gpu02")),
        run_id="other-host-run",
        now=NOW,
    )

    assert explain(rpc, "future-run") == {
        "waiting": True,
        "code": "not_before",
        "message": "Job is waiting until its configured not-before time.",
        "observed_at": NOW.isoformat(),
        "details": {"available_at": (NOW + timedelta(hours=1)).isoformat()},
        "next_action": "wait",
    }
    deadline = explain(rpc, "deadline-run")
    assert deadline["code"] == "deadline"
    assert deadline["details"] == {
        "deadline": (NOW + timedelta(hours=1)).isoformat(),
        "expected_duration_seconds": 7200.0,
    }
    other_host = explain(rpc, "other-host-run")
    assert other_host["code"] == "host_mismatch"
    assert other_host["next_action"] == "resubmit"


def test_show_explains_worker_unavailability_without_gpu_probe(tmp_path) -> None:
    probe = ExplanationProbe(error=AssertionError("GPU probe should not run"))
    rpc = explaining_rpc(tmp_path, probe, ready=False, reason="heartbeat is stale")
    rpc.queue.enqueue(JobSpec.model_validate(job_spec()), run_id="waiting-run", now=NOW)

    explanation = explain(rpc, "waiting-run")
    assert explanation["code"] == "worker_unavailable"
    assert explanation["details"] == {"worker_reason": "heartbeat is stale"}
    assert probe.calls == 0


@pytest.mark.parametrize("expired", [False, True])
def test_show_honors_only_live_leases_without_mutating_queue(tmp_path, expired) -> None:
    rpc = explaining_rpc(tmp_path, ExplanationProbe(gpu_snapshot(gpu(0))))
    exact_spec = JobSpec.model_validate(
        {**job_spec(), "resources": {"host": "gpu01", "gpus": [0], "memory_mib": 12000}}
    )
    leased_at = NOW - timedelta(minutes=1) if expired else NOW
    active = rpc.queue.enqueue(exact_spec, run_id="active-run", now=leased_at)
    rpc.queue.lease(
        active.run_id,
        server_id="gpu01",
        gpu_indices=[0],
        worker_id="worker-1",
        ttl=timedelta(seconds=30),
        expected_revision=active.revision,
        now=leased_at,
    )
    rpc.queue.enqueue(exact_spec, run_id="waiting-run", now=NOW)
    records_before = rpc.queue.list()

    explanation = explain(rpc, "waiting-run")

    if expired:
        assert explanation["code"] == "unknown"
        assert explanation["details"]["confirmation_required"] is True
        assert "occupied_gpu_indices" not in explanation["details"]
    else:
        assert explanation["code"] == "gpu_occupied"
        assert explanation["details"]["occupied_gpu_indices"] == [0]
    assert rpc.queue.list() == records_before


def test_show_reports_mixed_blockers_from_one_sample(tmp_path) -> None:
    probe = ExplanationProbe(gpu_snapshot(gpu(0, idle=False), gpu(1, free_mib=8000)))
    rpc = explaining_rpc(tmp_path, probe)
    resources = {"host": "gpu01", "gpu_count": 2, "memory_mib": 12000}
    spec = JobSpec.model_validate({**job_spec(), "resources": resources})
    rpc.queue.enqueue(spec, run_id="waiting-run", now=NOW)

    explanation = explain(rpc, "waiting-run")
    assert explanation["code"] == "unknown"
    assert explanation["details"]["observed_blockers"] == [
        "gpu_occupied",
        "insufficient_free_memory",
    ]
    assert probe.calls == 1


@pytest.mark.parametrize(
    ("limit", "free_mib", "code"),
    [(1, 24000, "gpu_job_limit_reached"), (2, 22500, "insufficient_free_memory")],
)
def test_show_explains_shared_slot_and_memory_reservations(tmp_path, limit, free_mib, code):
    sample = gpu_snapshot(gpu(0, free_mib=free_mib)).model_copy(update={"max_jobs_per_gpu": limit})
    rpc = explaining_rpc(tmp_path, ExplanationProbe(sample))
    spec = JobSpec.model_validate(
        {
            **job_spec(),
            "resources": {"host": "gpu01", "exclusive": False, "memory_mib": 11500},
        }
    )
    first = rpc.queue.enqueue(spec, run_id="leased", now=NOW)
    rpc.queue.lease(
        first.run_id,
        server_id="gpu01",
        worker_id="worker",
        gpu_indices=[0],
        gpu_uuids={0: "GPU-0"},
        samples=(sample, sample),
        max_jobs_per_gpu=limit,
        ttl=timedelta(seconds=30),
        expected_revision=first.revision,
        now=NOW,
    )
    rpc.queue.enqueue(spec, run_id="waiting", now=NOW)

    explanation = explain(rpc, "waiting")
    assert explanation["code"] == code
    # The lease holds this memory before its process appears.
    assert explanation["next_action"] == "wait"
    assert explanation["details"]["requested_memory_mib"] == 11500
    assert explanation["details"]["blocked_gpus"] == [
        {
            "gpu_index": 0,
            "reason": code,
            "max_jobs_per_gpu": limit,
            "available_memory_mib": free_mib - 11500,
            "jobs": [{"run_id": "leased", "exclusive": False, "memory_mib": 11500}],
        }
    ]


def test_show_validates_snapshot_freshness_after_probe_finishes(tmp_path) -> None:
    sampled_at = NOW + timedelta(milliseconds=500)
    probe = ExplanationProbe(gpu_snapshot(gpu(0)).model_copy(update={"sampled_at": sampled_at}))
    rpc = explaining_rpc(tmp_path, probe)
    rpc.clock = Mock(side_effect=[NOW, sampled_at])
    rpc.queue.enqueue(JobSpec.model_validate(job_spec()), run_id="waiting-run", now=NOW)

    explanation = explain(rpc, "waiting-run")
    assert explanation["code"] == "unknown"
    assert explanation["observed_at"] == sampled_at.isoformat()
    assert explanation["details"]["confirmation_required"] is True


@pytest.mark.parametrize(
    ("probe", "error"),
    [
        (
            ExplanationProbe(error=OSError("NVML unavailable\nwith details")),
            "OSError: NVML unavailable with details",
        ),
        (ExplanationProbe(gpu_snapshot(healthy=False)), "GPU probe failed"),
    ],
)
def test_show_preserves_job_and_queue_without_gpu_evidence(tmp_path, probe, error) -> None:
    rpc = explaining_rpc(tmp_path, probe)
    record = rpc.queue.enqueue(JobSpec.model_validate(job_spec()), run_id="waiting-run", now=NOW)

    response = rpc.handle(envelope("show", {"run_id": record.run_id, "explain": True}))

    assert response["ok"] is True
    assert response["result"]["job"] == record.model_dump(mode="json")
    assert response["result"]["explanation"]["code"] == "unknown"
    assert response["result"]["explanation"]["details"] == {"error": error}
    assert rpc.queue.list() == [record]


def test_show_explains_nonqueued_states_without_worker_or_gpu_probes(tmp_path, monkeypatch) -> None:
    rpc = unprobed_rpc(tmp_path)

    def advance(run_id: str, gpu_index: int, *statuses: JobStatus) -> None:
        queued = rpc.queue.enqueue(JobSpec.model_validate(job_spec()), run_id=run_id, now=NOW)
        rpc.queue.lease(
            run_id,
            server_id="gpu01",
            gpu_indices=[gpu_index],
            worker_id="worker-1",
            ttl=timedelta(seconds=30),
            expected_revision=queued.revision,
            now=NOW,
        )
        for status in statuses:
            fields = {}
            if status == JobStatus.RUNNING:
                fields["launch"] = LaunchInfo(pid=4242 + gpu_index, started_at=NOW)
            elif status == JobStatus.FAILED:
                fields["failure_reason"] = "process exited with code 17"
            rpc.queue.transition(run_id, status, now=NOW, **fields)

    started = (JobStatus.STARTING, JobStatus.RUNNING)
    advance("leased", 0)
    advance("starting", 1, JobStatus.STARTING)
    advance("running", 2, *started)
    advance("cancel_requested", 3, *started)
    rpc.queue.request_cancel("cancel_requested", now=NOW)
    advance("failed", 4, *started, JobStatus.FAILED)
    rpc.queue.enqueue(JobSpec.model_validate(job_spec()), run_id="cancelled", now=NOW)
    rpc.queue.request_cancel("cancelled", now=NOW)

    explanations = {}
    for status in ("leased", "starting", "running", "cancel_requested", "failed", "cancelled"):
        explanations[status] = explain(rpc, status)
        assert explanations[status]["code"] == status
        assert explanations[status]["waiting"] is (status in {"leased", "starting"})
    assert explanations["running"]["next_action"] == "inspect_logs"
    assert explanations["failed"]["details"]["failure_reason"] == "process exited with code 17"
    assert explanations["failed"]["next_action"] == "inspect_logs"

    monkeypatch.setattr(rpc.queue, "list", Mock(side_effect=OSError("unreadable peer")))
    result = rpc.show({"run_id": "running", "explain": True})
    assert result["job"]["status"] == "running"
    assert "unreadable peer" in result["explanation"]["details"]["gpu_peers_error"]


def test_logs_return_bounded_tail_across_console_log_files(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01", max_log_tail_bytes=10)
    submit(rpc)
    older = rpc.storage.prepare_log_file("run-001/console.log.1")
    current = rpc.storage.prepare_log_file("run-001/console.log")
    older.write_bytes(b"older\n")
    current.write_bytes(b"newest\n")
    os.utime(older, ns=(2, 2))
    os.utime(current, ns=(2, 2))

    response = rpc.handle(envelope("logs", {"run_id": "run-001", "tail_bytes": 10}))

    assert response["ok"] is True
    result = response["result"]
    assert result.pop("modified_at") == current.stat().st_mtime
    assert result.pop("sampled_at") >= current.stat().st_mtime
    assert isinstance(result.pop("utc_offset_seconds"), (float, int))
    assert result.pop("source") == str(current)
    assert result == {
        "run_id": "run-001",
        "content": "er\nnewest\n",
        "returned_bytes": 10,
        "truncated": True,
        "console_incomplete": False,
        "files": ["console.log.1", "console.log"],
    }


def test_compact_logs_filter_before_tail_and_keep_malformed_reports(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01", clock=lambda: NOW)
    rpc.queue.enqueue(
        JobSpec.model_validate(job_spec()), run_id="train", now=NOW - timedelta(hours=1)
    )
    common = {"phase": "train", "elapsed_seconds": 60, "timestamp": NOW.timestamp()}
    step = "GPUOPS_PROGRESS " + json.dumps({**common, "current": 1, "total": 2})
    work = "GPUOPS_COMPUTE " + json.dumps({**common, "precision": "bf16", "flops": 1e12})
    invalid = [
        step.replace('"total": 2', '"total": 0'),
        step.replace(str(NOW.timestamp()), str(NOW.timestamp() + 10)),
        work.replace('"elapsed_seconds": 60', '"elapsed_seconds": 9000'),
        "logged: " + work,
        "GPUOPS_COMPUTE {partial",
    ]
    visible = ("warning: 梯度\r\n" + "\n".join(invalid) + "\nloss=2.1\n").encode()
    reports = f"\n\x1b[32m{step}\x1b[0m\r\n\n{work}\n".encode() * 25
    raw = visible + reports
    # One compute record straddles the rotation boundary.
    rpc.storage.prepare_log_file("train/console.log.1").write_bytes(raw[:-20])
    current = rpc.storage.prepare_log_file("train/console.log")
    current.write_bytes(raw[-20:])
    params = {"run_id": "train", "filter_telemetry": True}
    result = rpc.logs({**params, "tail_bytes": 4096})
    assert result["content"].encode() == visible
    assert result["returned_bytes"] == len(visible)
    assert result["hidden_reports"] == 50 and result["truncated"] is False
    short = rpc.logs({**params, "tail_bytes": 9})
    assert short["content"] == "loss=2.1\n" and short["truncated"] is True
    assert rpc.logs({"run_id": "train"})["content"].encode() == raw


def test_compact_logs_limit_scanning_and_keep_partial_first_lines(tmp_path) -> None:
    row = b'GPUOPS_PROGRESS {"phase":"p","total":2,"current":1,"elapsed_seconds":1,"timestamp":1}\n'
    rpc = WorkerRpc(tmp_path, server_id="gpu01", clock=lambda: NOW, max_log_tail_bytes=len(row) * 2)
    rpc.queue.enqueue(
        JobSpec.model_validate(job_spec()),
        run_id="train",
        now=datetime.fromtimestamp(0, timezone.utc),
    )
    log = rpc.storage.prepare_log_file("train/console.log")
    params = {"run_id": "train", "filter_telemetry": True}
    log.write_bytes(row * 2)
    result = rpc.logs(params)
    assert result["content"] == "" and result["returned_bytes"] == 0
    assert result["hidden_reports"] == 2 and result["truncated"] is False
    log.write_bytes(b"quoted: " + row * 2)
    result = rpc.logs(params)
    assert result["content"].encode() == row
    assert result["hidden_reports"] == 1 and result["truncated"] is True


def test_logs_never_follow_symlinks(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")
    submit(rpc)
    external = tmp_path.parent / "private-experiment.log"
    external.write_text("do not expose", encoding="utf-8")
    run_directory = rpc.logs_directory / "run-001"
    run_directory.mkdir(mode=0o700)
    (run_directory / "console.log").symlink_to(external)

    response = rpc.handle(envelope("logs", {"run_id": "run-001"}))

    assert response["ok"] is False
    assert response["error"]["code"] == "log_not_found"
    assert "do not expose" not in json.dumps(response)


def test_health_reports_layout_usage_and_injected_budgets(tmp_path) -> None:
    rpc = WorkerRpc(
        tmp_path,
        server_id="gpu01",
        total_budget_bytes=10_000,
        log_budget_bytes=7_000,
        readiness_probe=lambda: (True, "ready"),
    )

    response = rpc.handle(envelope("health"))

    assert response["ok"] is True
    assert response["result"]["status"] == "ok"
    assert response["result"]["server_id"] == "gpu01"
    assert response["result"]["durable"] is True
    assert response["result"]["release"] == __version__
    assert response["result"]["worker"] == {
        "ready": True,
        "reason": "ready",
        "release": __version__,
        "error_code": None,
    }
    assert response["result"]["storage"]["total_budget_bytes"] == 10_000
    assert response["result"]["storage"]["log_budget_bytes"] == 7_000
    assert response["result"]["paths"] == {
        "queue": "queue",
        "runs": "runs",
        "logs": "logs",
    }


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({}, "invalid_envelope"),
        (envelope("terminate", {"run_id": "run-001"}), "method_not_found"),
        ({**envelope("health"), "extra": True}, "invalid_envelope"),
        ({**envelope("health"), "params": []}, "invalid_envelope"),
    ],
)
def test_fixed_envelope_rejects_unsupported_requests(tmp_path, payload, code) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")

    response = rpc.handle(payload)

    assert response["ok"] is False
    assert response["error"]["code"] == code


@pytest.mark.parametrize("payload", ["{", b'\xff{"method":"health"}'])
def test_unreadable_payloads_have_a_stable_error_envelope(tmp_path, payload) -> None:
    response = WorkerRpc(tmp_path, server_id="gpu01").handle_json(payload)

    assert response["api_version"] == RPC_API_VERSION
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_envelope"


def test_cancel_is_durable_and_idempotent(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")
    submit(rpc)

    first = rpc.handle(envelope("cancel", {"run_id": "run-001", "reason": "superseded"}))
    second = rpc.handle(envelope("cancel", {"run_id": "run-001"}))

    assert first["ok"] is True
    assert first["result"]["durable"] is True
    assert first["result"]["job"]["status"] == "cancelled"
    assert first["result"]["job"]["cancel_reason"] == "superseded"
    assert second["result"]["job"] == first["result"]["job"]
    assert rpc.queue.get("run-001").revision == first["result"]["job"]["revision"]


def test_submit_and_health_fail_closed_without_a_live_worker(tmp_path) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01")
    existing = rpc.queue.enqueue(JobSpec.model_validate(job_spec()), run_id="existing-run")

    health = rpc.handle(envelope("health"))
    response = rpc.handle(envelope("submit", {"run_id": "stopped-run", "job_spec": job_spec()}))
    shown = rpc.handle(envelope("show", {"run_id": existing.run_id}))

    assert health["ok"] is True
    assert health["result"]["status"] == "unavailable"
    assert health["result"]["durable"] is False
    assert health["result"]["worker"]["release"] is None
    assert response["ok"] is False
    assert response["error"]["code"] == "worker_unavailable"
    assert shown["result"]["job"] == existing.model_dump(mode="json")
    assert rpc.queue.list() == [existing]


@pytest.mark.parametrize("release", ["0.7.3", "0.7.4", "0.7.5", "0.7.6", "0.7.7", "0.7.8"])
def test_previous_wait_can_read_unchanged_jobs_during_rollout(tmp_path, release):
    rpc = WorkerRpc(tmp_path, server_id="gpu01")
    assert submit(rpc)["ok"]
    request = envelope("watch", {"run_ids": ["run-001"]})
    old = rpc.handle({**request, "release": release})
    assert old["result"]["jobs"] == rpc.handle(request)["result"]["jobs"]
    advanced = envelope("watch", {"run_ids": ["run-001"], "metrics": True})
    metrics = rpc.handle({**advanced, "release": release})
    if release == "0.7.8":
        assert metrics["result"]["jobs"] == old["result"]["jobs"]
    else:
        assert metrics["error"]["code"] == "version_mismatch"
    recap = envelope("recap", {"since": "2026-01-01T00:00:00+00:00"})
    assert rpc.handle({**recap, "release": release})["error"]["code"] == "version_mismatch"
    assert rpc.handle({**request, "release": "0.7.2"})["error"]["code"] == "version_mismatch"
    cancel = envelope("cancel", {"run_id": "run-001"})
    assert rpc.handle({**cancel, "release": release})["error"]["code"] == "version_mismatch"
    assert rpc.queue.get("run-001").status == JobStatus.QUEUED


@pytest.mark.parametrize(
    "client_release", ["0.3.0", "0.7.3", "0.7.4", "0.7.5", "0.7.6", "0.7.7", "0.7.8", None]
)
def test_rpc_rejects_mismatched_or_unversioned_client_before_dispatch(tmp_path, client_release):
    rpc = WorkerRpc(tmp_path, server_id="gpu01", readiness_probe=lambda: (True, "ready"))
    request = envelope("submit", {"run_id": "not-accepted", "job_spec": job_spec()})
    if client_release is None:
        del request["release"]
    else:
        request["release"] = client_release

    response = rpc.handle(request)

    assert response["request_id"] == request["request_id"]
    assert response["error"]["code"] == "version_mismatch"
    message = response["error"]["message"]
    assert (client_release or "unknown") in message
    assert __version__ in message
    assert "gpuops deploy install --server gpu01" in message
    assert rpc.queue.list() == []


@pytest.mark.parametrize("worker_release", ["0.3.0", None])
def test_submit_rejects_a_verified_running_worker_on_another_release(tmp_path, worker_release):
    identity = ProcessIdentity(pid=4321, start_time_ticks=9876, boot_id="boot-a")
    rpc = WorkerRpc(
        tmp_path,
        server_id="gpu01",
        clock=lambda: NOW,
        worker_inspector=lambda paths: inspect_worker(paths, identity_reader=lambda pid: identity),
    )
    from gpuops.worker.runtime import RuntimePaths

    paths = RuntimePaths.from_state_directory(tmp_path)
    write_process_identity(paths.pid_path, identity)
    write_heartbeat(
        paths.heartbeat_path,
        WorkerHeartbeat(
            server_id="gpu01",
            worker_id="gpu01:host",
            release=worker_release or __version__,
            pid=identity.pid,
            status="running",
            started_at=NOW,
            heartbeat_at=NOW,
            iteration=1,
            tick_failures=0,
        ),
    )
    if worker_release is None:
        raw = json.loads(paths.heartbeat_path.read_text())
        del raw["release"]
        paths.heartbeat_path.write_text(json.dumps(raw))

    health = rpc.handle(envelope("health"))["result"]
    response = rpc.handle(envelope("submit", {"run_id": "new-run", "job_spec": job_spec()}))

    assert health["release"] == __version__
    assert health["worker"]["release"] == worker_release
    assert health["worker"]["error_code"] == "version_mismatch"
    assert health["worker"]["ready"] is False
    assert response["error"]["code"] == "version_mismatch"
    assert "gpuops deploy install --server gpu01" in response["error"]["message"]
    assert rpc.queue.list() == []


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("history", {"limit": True}),
        ("history", {"limit": 0}),
        ("history", {"limit": 102}),
        ("history", {"limit": "50"}),
        ("history", {"project": []}),
        ("history", {"project": ""}),
        ("history", {"cursor": []}),
        # Valid base64 containing JSON null, not a history key.
        ("history", {"cursor": "bnVsbA"}),
        ("list", {"summary": "true"}),
        ("recap", {"since": NOW.isoformat(), "summary": "false"}),
        ("show", {"run_id": "run-001", "explain": 1}),
        ("logs", {"run_id": "run-001", "tail_bytes": 9}),
        ("logs", {"run_id": "run-001", "filter_telemetry": 1}),
        ("logs", {"run_id": "../outside", "tail_bytes": 8}),
        ("health", {"unexpected": True}),
    ],
)
def test_methods_reject_invalid_params(tmp_path, method, params) -> None:
    rpc = WorkerRpc(tmp_path, server_id="gpu01", max_log_tail_bytes=8)
    submit(rpc)
    result = rpc.handle(envelope(method, params))
    assert result["ok"] is False
    assert result["error"]["code"] == "invalid_params"


def test_warm_health_counts_jobs_without_reading_any_job_json(tmp_path, monkeypatch):
    from gpuops.core.queue import QueueStore

    rpc = WorkerRpc(tmp_path, server_id="gpu01", readiness_probe=lambda: (True, "ready"))
    for i in range(20):
        rpc.queue.enqueue(
            JobSpec.model_validate(job_spec(job_id=f"health-{i}")), run_id=f"health-{i}"
        )
        rpc.queue.request_cancel(f"health-{i}")
    first = rpc.health({})
    assert first["queue"]["jobs"] == 20
    assert first["storage"]["total_bytes"] == rpc.storage.usage().total_bytes

    def no_records(*args, **kwargs):
        raise AssertionError("health must not deserialize queue records")

    monkeypatch.setattr(QueueStore, "_all_unlocked", no_records)
    monkeypatch.setattr(QueueStore, "list", no_records)
    monkeypatch.setattr(QueueStore, "summaries", no_records)
    reopened = WorkerRpc(tmp_path, server_id="gpu01", readiness_probe=lambda: (True, "ready"))
    response = reopened.handle(envelope("health"))
    assert response["ok"] is True
    assert response["result"]["queue"] == {"jobs": 20}


def test_empty_rotated_log_does_not_redate_previous_progress(tmp_path):
    rpc = WorkerRpc(tmp_path, server_id="gpu01")
    submit(rpc)
    previous = rpc.storage.prepare_log_file("run-001/console.log.1")
    previous.write_text("epoch=2/3 seconds=100\n")
    current = rpc.storage.prepare_log_file("run-001/console.log")
    current.write_text("")
    os.utime(previous, (100, 100))
    os.utime(current, (200, 200))
    result = rpc.handle(envelope("logs", {"run_id": "run-001"}))["result"]
    assert result["modified_at"] == 100
    assert result["content"] == previous.read_text()
    assert result["source"] == str(previous)
