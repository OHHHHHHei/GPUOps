import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from gpuops.control import RemoteTarget
from gpuops.history import RecapPage
from gpuops.models import Allocation, JobRecord, JobSpec, JobStatus, JobSummary, LaunchInfo
from gpuops.recap import collect_recap
from gpuops.worker.accounting import supervisor_exit
from gpuops.worker.app import WorkerReadiness
from gpuops.worker.rpc import WorkerRpc
from gpuops.worker.supervisor_records import SupervisorResult

START = datetime(2026, 12, 1, tzinfo=timezone.utc)
EXIT = START + timedelta(minutes=15)
OBSERVED = START + timedelta(hours=5)


def job(status=JobStatus.SUCCEEDED, launch_token="token"):
    return JobRecord(
        run_id="run-1",
        spec=JobSpec(id="test", project="project", command=["train"], working_directory="/work"),
        status=status,
        created_at=START,
        allocation=Allocation(
            server_id="gpu01",
            worker_id="worker",
            gpu_indices=[0],
            leased_at=START,
            lease_expires_at=START + timedelta(seconds=30),
            lease_token="lease",
        ),
        launch=LaunchInfo(pid=123, started_at=START, external_id=launch_token),
        finished_at=OBSERVED if status.terminal else None,
    )


def write_result(root, directory="run-1", **updates):
    data = SupervisorResult(
        run_id=directory,
        launch_token="token",
        exit_code=0,
        started_at=START.isoformat(),
        finished_at=EXIT.astimezone(timezone(timedelta(hours=8))).isoformat(),
    ).as_json_dict()
    path = root / directory / "result.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({**data, **updates}))


@pytest.mark.parametrize(
    ("status", "code"),
    [(JobStatus.SUCCEEDED, 0), (JobStatus.FAILED, 1), (JobStatus.CANCELLED, -15)],
)
def test_recap_stops_counting_at_exit_during_worker_downtime(tmp_path, status, code):
    record = job(status)
    write_result(tmp_path, exit_code=code)
    original = JobSummary.from_record(record)
    assert supervisor_exit(record, tmp_path, OBSERVED) == EXIT
    assert JobSummary.from_record(record) == original


@pytest.mark.parametrize(
    "override",
    [
        {"run_id": "different"},
        {"launch_token": "different"},
        {"schema": "legacy"},
        {"exit_code": None},
        {"finished_at": "invalid"},
        {"finished_at": EXIT.replace(tzinfo=None).isoformat()},
        {"finished_at": (START - timedelta(seconds=1)).isoformat()},
        {"finished_at": (OBSERVED + timedelta(seconds=1)).isoformat()},
    ],
)
def test_inconsistent_result_preserves_queue_time(tmp_path, override):
    record = job()
    write_result(tmp_path, **override)
    assert supervisor_exit(record, tmp_path, OBSERVED + timedelta(hours=1)) is None


def test_missing_result_is_read_only_and_corruption_is_local(tmp_path):
    record = job()
    path = tmp_path / record.run_id / "result.json"
    assert supervisor_exit(record, tmp_path, OBSERVED) is None
    assert not path.parent.exists()
    path.parent.mkdir()
    path.write_bytes(b"{")
    assert supervisor_exit(record, tmp_path, OBSERVED) is None


@pytest.mark.parametrize("summary", [False, True])
def test_live_summary_preserves_status_but_counts_only_until_verified_exit(tmp_path, summary):
    rpc = WorkerRpc(tmp_path, server_id="gpu01", clock=lambda: OBSERVED)
    record = job(JobStatus.RUNNING)
    path = rpc.queue.jobs_directory / "run-1.json"
    path.write_text(record.model_dump_json())
    write_result(rpc.runs_directory)
    assert supervisor_exit(job(launch_token=None), rpc.runs_directory, OBSERVED) is None
    assert supervisor_exit(record, rpc.runs_directory, START) is None

    class Local:
        async def recap_page(self, target, *, since, project, cursor, summary=False):
            return RecapPage.model_validate(
                rpc.recap({"since": since.isoformat(), "summary": summary})
            )

    report = asyncio.run(
        collect_recap(
            Local(),
            [RemoteTarget("gpu01", "local")],
            now=OBSERVED,
            state_root=tmp_path,
            summary=summary,
        )
    )
    assert report["partial"] and report["errors"][0]["error_code"] == "pending_reconciliation"
    assert report["totals"]["card_hours"] == 0.25
    row = report["projects"][0]["jobs"][0]
    assert row["status"] == "running" and row["finished_at"] is None
    assert datetime.fromisoformat(row["supervisor_exited_at"]) == EXIT
    assert JobRecord.model_validate_json(path.read_text()) == record
    with patch("gpuops.worker.rpc.worker_readiness", return_value=WorkerReadiness(True, "ready")):
        page = rpc.recap({"since": START.isoformat(), "summary": summary})
    assert not page["errors"]
    assert page["jobs"][0]["details"]["supervisor_exited_at"] == row["supervisor_exited_at"]


def test_recap_pages_by_queue_time_even_when_corrected_exits_empty_a_page(tmp_path, monkeypatch):
    monkeypatch.setattr("gpuops.worker.rpc.RECAP_PAGE_SIZE", 100)
    rpc = WorkerRpc(tmp_path, server_id="gpu01", clock=lambda: OBSERVED)
    record = job()
    for i in range(101):
        # The Worker noticed the 100 earlier exits after the one genuinely in the window.
        entry = record.model_copy(
            update={"run_id": f"run-{i}", "finished_at": OBSERVED - timedelta(seconds=i)}
        )
        (rpc.queue.jobs_directory / f"{entry.run_id}.json").write_text(entry.model_dump_json())
        if i < 100:
            write_result(rpc.runs_directory, entry.run_id)
    params = {"since": (EXIT + timedelta(seconds=1)).isoformat()}
    page = rpc.recap(params)
    assert not page["errors"] and not page["jobs"] and page["next_cursor"]
    last = rpc.recap({**params, "cursor": page["next_cursor"]})
    assert [item["summary"]["run_id"] for item in last["jobs"]] == ["run-100"]
    assert not last["next_cursor"]
