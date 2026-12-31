"""The project recap reads the fleet, even when no chat registration exists."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from gpuops import __version__
from gpuops.cli import main
from gpuops.cli_output import recap_summary_view, recap_view
from gpuops.control import RemoteTarget
from gpuops.followups import Followup, FollowupStore
from gpuops.models import JobRecord, JobSpec
from gpuops.recap import collect_recap
from gpuops.transport import SshWorkerTransport
from gpuops.worker.rpc import RPC_API_VERSION, WorkerRpc

NOW = datetime(2026, 12, 26, 10, tzinfo=timezone.utc)
A = RemoteTarget("gpu01", "a")
B = RemoteTarget("gpu02", "b")


def job(run, project="alpha", *, status="succeeded", start=2, finish=1, shared=False, cards=1):
    spec = JobSpec(
        id="eval",
        project=project,
        command=["private-command"],
        working_directory="/work",
        resources={"exclusive": not shared, "memory_mib": 3000, "gpu_count": cards},
        metadata={
            "purpose": "select model",
            "revision": "run-v3",
            "seed": "2",
            "result_path": "metrics.json",
            "other": "secret",
        },
    )
    launched = start is not None
    created = NOW - timedelta(hours=(start or 0) + 1)
    return JobRecord(
        run_id=run,
        spec=spec,
        status=status,
        created_at=created,
        launch={"started_at": NOW - timedelta(hours=start), "pid": 42} if launched else None,
        allocation={
            "server_id": "gpu01",
            "gpu_indices": list(range(cards)),
            "worker_id": "w",
            "lease_token": "private-lease",
            "leased_at": created,
            "lease_expires_at": created + timedelta(seconds=30),
        }
        if launched
        else None,
        finished_at=NOW - timedelta(hours=finish) if finish is not None else None,
    )


class Fleet(SshWorkerTransport):
    """Exercise the real server page, index, RPC and controller, without SSH."""

    def __init__(self, records, root):
        self.workers = {}
        for target, jobs in records.items():
            rpc = WorkerRpc(root / target.server_id, server_id=target.server_id, clock=lambda: NOW)
            for record in jobs:
                (rpc.queue.jobs_directory / f"{record.run_id}.json").write_text(
                    record.model_dump_json()
                )
            self.workers[target] = rpc
        self.calls = []
        self.offline = set()
        self.unobservable = set()

    async def _rpc(self, target, method, params):
        self.calls.append((method, target))
        if target in self.offline:
            raise ConnectionError("offline")

        def observe(records, health, runs_directory, *, batch_paths):
            assert batch_paths
            if target in self.unobservable:
                raise TimeoutError("timeout")
            return {
                "x": {"result": {"status": "stale"}},
                "active": {
                    "health": {"status": "possibly_stalled", "message": "Quiet for twenty minutes."}
                },
            }

        with patch("gpuops.worker.rpc.observe_jobs", observe):
            reply = self.workers[target].handle(
                {
                    "api_version": RPC_API_VERSION,
                    "release": __version__,
                    "method": method,
                    "params": params,
                }
            )
        assert reply["ok"], reply
        assert not any(text in json.dumps(reply) for text in ("private-", "secret", "ssh_host"))
        return reply["result"]


def test_recap_carries_cancellation_without_reporting_a_failure(tmp_path):
    stopped = job("stopped", status="cancelled").model_copy(
        update={"cancel_requested_at": NOW - timedelta(hours=1), "cancel_reason": "superseded"}
    )
    value = asyncio.run(
        collect_recap(Fleet({A: [stopped]}, tmp_path), [A], now=NOW, state_root=tmp_path)
    )
    for view in (value, recap_view(value, 0, 10)):
        row = view["projects"][0]["jobs"][0]
        assert row["cancel_reason"] == "superseded"
        assert row["cancel_requested_at"] == "2026-12-26T09:00:00Z"
        assert not row.get("issues")


def test_time_window_shared_accounting_and_cross_host_identity(tmp_path):
    fleet = Fleet(
        {
            A: [
                job("x", cards=2),
                job("old", start=40, finish=25),
                job("q", start=None, finish=None, status="queued"),
            ],
            B: [
                job("x", "beta", status="failed"),
                job("active", "beta", start=30, finish=None, status="running", shared=True),
            ],
        },
        tmp_path,
    )
    value = asyncio.run(collect_recap(fleet, [A, B], now=NOW, state_root=tmp_path))
    assert not value["partial"]
    assert value["totals"] == {
        "count": 4,
        "compute": {
            "flops": None,
            "coverage_percent": 0.0,
            "jobs": {"reported": 0, "incomplete": 0, "none": 0, "not_saved": 2, "implausible": 0},
            "started_before_window": 0,
            "running_excluded": 1,
            "by_workload": {},
            "by_status": {},
        },
        "counts": {"queued": 1, "failed": 1, "running": 1, "succeeded": 1},
        "issues": 3,
        "job_gpu_hours": 27,
        "by_workload": {"unlabeled": {"count": 4, "card_hours": 26, "job_gpu_hours": 27}},
        "labeled_percent": 0,
        "card_hours": 26,
        "sharing_allowed_gpu_hours": 24,
        "gpu_hours_by_status": {"succeeded": 2, "failed": 1, "running": 24, "queued": 0},
        "gpu_hours_by_server": {"gpu01": 2, "gpu02": 25},
        "wait_hours": 3,
    }
    beta, alpha = value["projects"]
    assert beta["project"] == "beta" and alpha["project"] == "alpha"
    assert alpha["jobs"][0]["issues"] == ["result_stale"]
    assert alpha["jobs"][0]["purpose"] == "select model"
    assert alpha["jobs"][0]["code_revision"] == "run-v3"
    assert "possibly_stalled" in beta["jobs"][0]["issues"] + beta["jobs"][1]["issues"]
    assert not any(token in json.dumps(value) for token in ("private-", "secret", "ssh_host"))
    assert fleet.calls.count(("recap", A)) == fleet.calls.count(("recap", B)) == 1


def test_long_recap_uses_one_request_per_host_and_skips_unrelated_history(tmp_path):
    records = [job(f"recent-{i}") for i in range(900)]
    records.extend([job("boundary", start=721, finish=720), job("too-old", start=722, finish=721)])
    fleet = Fleet({A: records, B: [job("active", status="running", finish=None)]}, tmp_path)
    worker = fleet.workers[A]
    with patch.object(worker, "_get_job", wraps=worker._get_job) as fetch:
        data = asyncio.run(collect_recap(fleet, [A, B], since="30d", now=NOW, state_root=tmp_path))
    assert not data["partial"]
    assert data["totals"]["count"] == 902
    assert len(fleet.calls) == 2 and fetch.call_count == 901
    assert all(call.args != ("too-old",) for call in fetch.call_args_list)


def test_summary_matches_window_without_result_checks_or_wait_records(tmp_path):
    first = job("a", shared=True, cards=2)
    first.spec.metadata["workload"] = "training"
    runs = [
        first,
        job("b", shared=True, status="failed"),
        job("c", "other", status="running", finish=None),
        job("x", "zeta"),
    ]
    fleet = Fleet({A: runs, B: []}, tmp_path)
    fleet.offline.add(B)
    full = asyncio.run(collect_recap(fleet, [A, B], now=NOW, state_root=tmp_path))
    fleet.unobservable.add(A)
    with patch("gpuops.worker.rpc.queue_wait", side_effect=AssertionError):
        data = asyncio.run(collect_recap(fleet, [A, B], now=NOW, state_root=tmp_path, summary=True))
    assert not {"trend", "top_failures"} & data.keys()
    assert not any(text in json.dumps(data) for text in ("metrics.json", "select model", "run-v3"))
    assert recap_summary_view(data) == recap_summary_view(full)


def test_partial_fleet_does_not_lose_other_pages_or_costs(tmp_path, monkeypatch):
    monkeypatch.setattr("gpuops.worker.rpc.RECAP_PAGE_SIZE", 100)
    fleet = Fleet({A: [job(f"trial-{i}") for i in range(104)], B: []}, tmp_path)
    fleet.offline.add(B)
    fleet.unobservable.add(A)
    value = asyncio.run(collect_recap(fleet, [A, B], now=NOW, state_root=tmp_path))
    assert value["partial"] and value["totals"]["job_gpu_hours"] == 104
    assert len({j["run_id"] for j in value["projects"][0]["jobs"]}) == 104
    assert fleet.calls.count(("recap", A)) == 2
    assert {e["scope"] for e in value["errors"]} == {"recap", "watch"}
    assert value["projects"][0]["jobs"][0]["issues"] == ["unobserved"]

    # Failure on a later page must not replace the first page with an empty result.
    fleet.unobservable.clear()
    fetch = fleet.recap_page

    async def interrupted(target, **params):
        if params["cursor"]:
            raise ConnectionError("offline")
        return await fetch(target, **params)

    fleet.recap_page = interrupted
    partial = asyncio.run(collect_recap(fleet, [A], now=NOW, state_root=tmp_path))
    assert partial["partial"] and partial["totals"]["count"] == 100
    assert partial["errors"][0]["scope"] == "recap"


def test_notes_use_group_membership_and_exclude_other_chat_details(tmp_path):
    events = FollowupStore(tmp_path / "followups/records")
    base = {
        "run_id": "a",
        "server_id": "gpu01",
        "ssh_host": "private-control",
        "thread_id": "private-chat",
        "workspace": "private-workspace",
        "action": "private-prompt",
        "status": "completed",
        "outcomes": [{"server_id": "gpu01", "run_id": i} for i in ("a", "b", "c")],
    }
    events.save(Followup(**base, mode="all_terminal", summary="Together", needs_user=True))
    events.save(Followup(**base, mode="per_job", summary="Only A"))
    (events.directory / "bad.json").write_text("not JSON")
    fleet = Fleet({A: [job("a"), job("b"), job("c", "beta")]}, tmp_path)
    result = asyncio.run(collect_recap(fleet, [A], now=NOW, state_root=tmp_path))
    assert result["partial"] and result["invalid_local_records"] == 1
    first, second = result["projects"]
    assert [n["summary"] for n in first["notes"]] == ["Together", "Only A"]
    assert [n["summary"] for n in second["notes"]] == ["Together"]
    assert first["needs_user"] == 1 and second["needs_user"] == 1
    assert "private-" not in json.dumps(result)


def test_cli_and_web_read_same_filtered_fleet(monkeypatch, tmp_path, capsys):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from gpuops.web.app import create_app
    from gpuops.web.control_provider import ControlDashboardProvider
    from gpuops.web.provider import DemoProvider

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("gpuops.recap.utc_now", lambda: NOW)
    fleet = Fleet({A: [job("x"), job("y", "other")], B: []}, tmp_path)
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", lambda: fleet)
    monkeypatch.setattr(
        "gpuops.cli.select_client_targets",
        lambda _: [type("Target", (), {"id": "gpu01", "ssh_host": "a"})()],
    )
    assert main(["recap", "--since", "2h", "--project", "alpha", "--json", "--full"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result.pop("ok") and result["totals"]["count"] == 1
    fleet.unobservable.add(A)
    assert main(["recap", "--since", "2h", "--project", "alpha", "--json", "--summary"]) == 0
    fleet.unobservable.clear()
    compact = json.loads(capsys.readouterr().out)
    assert compact["ok"] and compact["totals"]["count"] == 1
    assert compact["projects"][0]["project"] == "alpha"
    assert all("jobs" not in p and "notes" not in p for p in [compact, *compact["projects"]])
    assert compact["totals"]["compute"]["jobs"]["not_saved"] == 1
    assert not {"next_offset", "trend", "top_failures"} & compact.keys()
    for flag in (["--full"], ["--limit", "2"], ["--offset", "0"]):
        assert main(["recap", "--summary", "--json", *flag]) != 0
        assert "invalid_argument" in capsys.readouterr().out
    provider = ControlDashboardProvider(DemoProvider(), fleet, [A], clock=lambda: NOW)
    client = TestClient(create_app(provider))
    assert client.get("/api/v1/recap?since=2h&project=alpha").json() == result
    assert client.get("/api/v1/recap?since=0h").status_code == 400
    assert TestClient(create_app()).get("/api/v1/recap").json()["totals"]["count"] == 7


def test_card_time_merges_concurrent_runs_without_hiding_work(tmp_path):
    records = [
        job(f"shared-{i}", project=f"p{i % 2}", start=11, finish=1, shared=True) for i in range(4)
    ]
    fleet = Fleet({A: records}, tmp_path)
    result = asyncio.run(collect_recap(fleet, [A], now=NOW, state_root=tmp_path))
    assert result["totals"]["job_gpu_hours"] == 40
    assert result["totals"]["card_hours"] == 10
    assert all(p["card_hours"] == 10 and p["job_gpu_hours"] == 20 for p in result["projects"])


def test_invalid_window_does_not_contact_servers(tmp_path):
    fleet = Fleet({A: []}, tmp_path)
    with pytest.raises(ValueError):
        asyncio.run(collect_recap(fleet, [A], since="9999999d"))
    assert not fleet.calls


def test_workload_unions_cross_projects_midnight_and_include_failed_retries(tmp_path):
    training = job("train", start=15, finish=10, shared=True)
    retry = job("again", "second", start=14, finish=10, status="failed", shared=True)
    evaluation = job("eval", start=13, finish=9, shared=True)
    for run in (training, retry):
        run.spec.metadata["workload"] = "training"
    evaluation.spec.metadata["workload"] = "evaluation"
    fleet = Fleet({A: [training, retry, evaluation]}, tmp_path)
    data = asyncio.run(collect_recap(fleet, [A], since="3d", now=NOW, state_root=tmp_path))
    totals = data["totals"]
    assert (totals["card_hours"], totals["job_gpu_hours"], totals["labeled_percent"]) == (
        6,
        13,
        100,
    )
    assert totals["by_workload"] == {
        "training": {"count": 2, "card_hours": 5, "job_gpu_hours": 9},
        "evaluation": {"count": 1, "card_hours": 4, "job_gpu_hours": 4},
    }
    assert totals["gpu_hours_by_status"]["failed"] == 4
    assert sorted(p["card_hours"] for p in data["projects"]) == [4, 6]
    assert [p["card_hours"] for p in data["trend"]] == [0, 0, 5, 1]
    assert [p["training_card_hours"] for p in data["trend"]] == [0, 0, 5, 0]
    assert data["top_failures"] == [
        {"project": "second", "run_id": "again", "server_id": A.server_id, "job_gpu_hours": 4}
    ]
    assert data["trend"][0]["from"] == data["from"] and data["trend"][-1]["to"] == data["to"]
    assert {row["workload"] for p in recap_view(data, 0, 10)["projects"] for row in p["jobs"]} == {
        "training",
        "evaluation",
    }


def test_cost_ranking_uses_clipped_multigpu_time_and_label_coverage(tmp_path):
    from gpuops.models import UnsupportedSubmissionOptions, validate_new_submission

    records = [job(f"f{i}", start=i + 1, finish=1, status="failed") for i in range(1, 5)]
    multi = job("multi", start=3, finish=1, status="failed", cards=2)
    multi.spec.metadata["workload"] = "inference"
    validate_new_submission(multi.spec)
    records[0].spec.metadata["workload"] = "invalid"
    with pytest.raises(UnsupportedSubmissionOptions, match="metadata.workload"):
        validate_new_submission(records[0].spec)
    fleet = Fleet({A: [multi, *records], B: []}, tmp_path)
    fleet.offline.add(B)
    data = asyncio.run(collect_recap(fleet, [A, B], since="4h", now=NOW, state_root=tmp_path))
    assert [r["run_id"] for r in data["top_failures"]] == ["multi", "f3", "f4"]
    assert [r["job_gpu_hours"] for r in data["top_failures"]] == [4, 3, 3]
    compact = recap_summary_view(data)
    assert compact["partial"] and compact["errors"][0]["server_id"] == B.server_id
    assert compact["projects"][0]["failed_job_gpu_hours"] == 13
    assert compact["totals"]["labeled_percent"] == 30.77
    assert compact["totals"]["by_workload"]["unlabeled"]["job_gpu_hours"] == 9
    assert len(data["trend"]) == 4 and sum(t["card_hours"] for t in data["trend"]) == 5
    assert "multi" not in json.dumps(compact)


def test_summary_prefers_union_excludes_zero_cost_failures_and_skips_charts(tmp_path):
    members = [
        job("first", shared=True),
        job("second", shared=True),
        job("prestart", start=None, finish=0, status="failed"),
    ]
    for r in members:
        r.spec.metadata["workload"] = "training"
    fleet = Fleet({A: members}, tmp_path)

    def fetch(charts):
        return asyncio.run(
            collect_recap(
                fleet, [A], since="367d", now=NOW, state_root=tmp_path, include_charts=charts
            )
        )

    value = fetch(True)
    points = value["trend"]
    assert 1 < len(points) <= 91 and points[-1]["to"] == NOW.isoformat()
    assert not value["top_failures"]
    with patch("gpuops.recap._trend", side_effect=AssertionError):
        compact = recap_summary_view(fetch(False))
    p = compact["projects"][0]
    assert p["training_card_hours"] == 1 and p["job_gpu_hours"] == 2
    assert "failed_job_gpu_hours" not in p
    assert compact == recap_summary_view(value)


def test_label_coverage_zero_is_never_negative_after_regrouping_status():
    from gpuops.recap import _account

    # The same 0.6 seconds add up differently by status and per individual job.
    row = dict(
        server_id="gpu01",
        _span=None,
        issues=[],
        status="succeeded",
        allows_sharing=False,
        wait_seconds=0,
    )
    totals = _account(
        [
            {**row, "gpu_seconds": 0.1},
            {**row, "status": "failed", "gpu_seconds": 0.1},
            {**row, "gpu_seconds": 0.4},
        ]
    )
    assert str(totals["labeled_percent"]) == "0.0"
