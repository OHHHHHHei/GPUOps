"""The project recap reads the fleet, even when no chat registration exists."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from gpuops import __version__
from gpuops.cli import main
from gpuops.cli_output import recap_view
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

        def observe(records, health, runs_directory):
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
        "counts": {"queued": 1, "failed": 1, "running": 1, "succeeded": 1},
        "issues": 3,
        "job_gpu_hours": 27,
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


def test_partial_fleet_does_not_lose_other_pages_or_costs(tmp_path):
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
