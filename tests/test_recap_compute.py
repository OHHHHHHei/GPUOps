"""Project FLOPs, from the durable Worker report through the Web and CLI."""

import asyncio
import json
from datetime import timedelta
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from test_recap import NOW, A, B, Fleet, job

from gpuops.cli_output import recap_summary_view, recap_view
from gpuops.recap import collect_recap
from gpuops.web.app import create_app
from gpuops.web.control_provider import ControlDashboardProvider
from gpuops.web.provider import DemoProvider
from gpuops.worker.metrics import save_reports


def save(fleet, target, record, **extra):
    path = fleet.workers[target].runs_directory / record.run_id / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"started_at": record.launch.started_at.isoformat(), **extra}
    path.write_text(json.dumps(data))
    return path


def read(fleet, root, *, since="24h", now=NOW, **opts):
    return asyncio.run(
        collect_recap(fleet, list(fleet.workers), now=now, since=since, state_root=root, **opts)
    )


def test_counts_full_phases_once_and_never_reads_the_console(tmp_path):
    first = job("long", start=30, finish=2, cards=2, shared=True)
    first.spec.metadata["workload"] = "training"
    retry = job("retry", start=2, finish=1, shared=True, status="failed")
    retry.spec.metadata["workload"] = "training"
    other = job("long", "beta", status="cancelled")
    fleet = Fleet({A: [first, retry], B: [other]}, tmp_path)
    worker = fleet.workers[A]
    folder = worker.logs_directory / first.run_id
    folder.mkdir(parents=True)
    (worker.runs_directory / first.run_id).mkdir(parents=True)

    def line(name, at, amount):
        return "GPUOPS_COMPUTE " + json.dumps(
            {
                "phase": name,
                "timestamp": first.launch.started_at.timestamp() + at,
                "elapsed_seconds": 100,
                "flops": amount,
                "precision": "bf16",
            }
        )

    data = [line("secret", 100, 50e15)] * 2 + [line("eval", 200, 8e15), line("secret", 300, 60e15)]
    (folder / "console.log").write_text("\n".join(data) + "\n")
    save_reports(first, worker.runs_directory, worker.logs_directory, dict)
    save(fleet, A, retry, compute={"possibly_incomplete": True, "phases": [{"flops": 2e15}]})
    save(fleet, B, other, compute={"issue": "peak_unknown", "phases": [{"flops": 10e15}]})
    with patch("gpuops.worker.metrics.read_console", side_effect=AssertionError):
        full = read(fleet, tmp_path)
        compact = recap_summary_view(read(fleet, tmp_path, summary=True))
    result = full["totals"]["compute"]
    assert result["flops"] == 130e15
    assert result["coverage_percent"] == 100 and result["started_before_window"] == 1
    assert result["by_status"] == {"succeeded": 118e15, "failed": 2e15, "cancelled": 10e15}
    assert result["by_workload"] == {"training": 120e15, "unlabeled": 10e15}
    assert result["jobs"]["incomplete"] == 1
    assert compact["totals"]["compute"] == result
    assert {r["project"]: r["compute"]["flops"] for r in compact["projects"]} == {
        "alpha": 120e15,
        "beta": 10e15,
    }
    page = recap_view(full, 0, 1)
    assert page["totals"]["compute"] == result
    assert all(p["compute"] for p in page["projects"])
    assert [j["compute"] for p in page["projects"] for j in p["jobs"]]
    assert "phases" not in json.dumps(full)
    assert fleet.calls == [("recap", A), ("recap", B)] * 2


def test_coverage_uses_whole_job_hours_and_omits_unlaunched_and_inflight(tmp_path):
    long = job("long", start=51, finish=1, shared=True, cards=2)
    over = job("impossible", start=3, finish=1, shared=True)
    runs = [
        long,
        over,
        job("none", start=4, finish=1),
        job("no-file", start=6, finish=1),
        job("q", start=None, finish=None, status="queued"),
        job("stopped", start=None, status="cancelled"),
        job("live", start=60, finish=None, status="running"),
    ]
    fleet = Fleet({A: runs}, tmp_path)
    save(fleet, A, long, compute={"phases": [{"flops": 5e15} for _ in range(40)]})
    save(
        fleet,
        A,
        over,
        compute={"phases": [{"flops": 1e30, "issue": "above_peak"}, {"flops": 2e15}]},
    )
    save(fleet, A, runs[2], report_status="none")
    info = read(fleet, tmp_path, since="2h")["totals"]["compute"]
    assert info["coverage_percent"] == 90.91
    assert info["flops"] == 2e17 and info["started_before_window"] == 4
    assert info["running_excluded"] == 1
    assert info["jobs"] == {
        "reported": 1,
        "incomplete": 0,
        "none": 1,
        "not_saved": 1,
        "implausible": 1,
    }


@pytest.mark.parametrize(
    "data,status",
    [
        ({"started_at": "a previous launch", "compute": {"phases": [{"flops": 12}]}}, "not_saved"),
        ({"compute": {"issue": "invalid_record"}}, "implausible"),
        ({"compute": {"issue": "no_work_reported"}}, "none"),
        ({"report_status": "partial"}, "not_saved"),
        ({"progress": {"phase": "training"}}, "none"),
        ({"compute": {"phases": [{"flops": "invalid"}]}}, "implausible"),
        ({"compute": {"phases": [{"flops": 4}], "issue": "above_peak"}}, "implausible"),
    ],
)
def test_absent_and_rejected_reports_never_look_like_zero(tmp_path, data, status):
    member = job("example")
    fleet = Fleet({A: [member]}, tmp_path)
    save(fleet, A, member, **data)
    info = read(fleet, tmp_path)["totals"]["compute"]
    assert info["flops"] is None and info["jobs"][status] == 1 and info["coverage_percent"] == 0


def test_finished_during_read_or_on_a_faster_server_is_already_settled(tmp_path):
    member = job("faster", start=1, finish=-0.1)
    fleet = Fleet({A: [member]}, tmp_path)
    save(fleet, A, member, compute={"phases": [{"flops": 1e18}]})
    for summary in (False, True):
        info = read(fleet, tmp_path, summary=summary)["totals"]["compute"]
        assert info["flops"] == 1e18
        assert info["jobs"]["reported"] == 1
        assert info["coverage_percent"] == 100
        assert info["started_before_window"] == info["running_excluded"] == 0


def test_out_of_range_sum_does_not_break_the_rest_of_the_recap(tmp_path):
    members = [job("first"), job("second")]
    fleet = Fleet({A: members}, tmp_path)
    for member in members:
        save(fleet, A, member, compute={"phases": [{"flops": 1e308}]})
    info = read(fleet, tmp_path)["totals"]["compute"]
    assert info["jobs"]["reported"] == 2
    assert info["flops"] is None
    assert info["by_workload"] == {"unlabeled": None}
    assert info["by_status"] == {"succeeded": None}


def test_all_history_pages_projects_and_disjoint_windows(tmp_path, monkeypatch):
    monkeypatch.setattr("gpuops.worker.rpc.RECAP_PAGE_SIZE", 1)
    records = [
        job("before", start=1000, finish=25),
        job("edge", start=40, finish=24),
        job("after", start=30, finish=1),
    ]
    fleet = Fleet({A: records, B: []}, tmp_path)
    for i, r in enumerate(records):
        save(fleet, A, r, compute={"phases": [{"flops": 10**i}]})
    fleet.offline.add(B)
    # At the earlier read only the first job had reached a terminal state.
    earlier = Fleet({A: records[:1]}, tmp_path / "earlier")
    save(earlier, A, records[0], compute={"phases": [{"flops": 1}]})
    left = read(earlier, tmp_path, now=NOW - timedelta(days=1))
    right = read(fleet, tmp_path)
    assert left["totals"]["compute"]["flops"] == 1
    assert right["totals"]["compute"]["flops"] == 110
    provider = ControlDashboardProvider(DemoProvider(), fleet, [A, B], clock=lambda: NOW)
    with TestClient(create_app(provider)) as client:
        all_time = client.get("/api/v1/recap?since=all&project=alpha").json()
    assert all_time["partial"] and all_time["totals"]["compute"]["flops"] == 111
    assert all_time["from"] == records[0].created_at.isoformat()
    assert all_time["trend"][0]["from"] == all_time["from"]
    assert all_time["totals"]["compute"]["started_before_window"] == 0
    empty = read(fleet, tmp_path, since="all", project="absent")
    assert empty["from"] == empty["to"] and not empty["trend"]
    assert empty["totals"]["compute"]["coverage_percent"] is None
