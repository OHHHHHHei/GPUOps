"""Exercise the overview at its public Web boundary, including the real watch RPC."""

import asyncio
import json
import time
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from test_compute import NOW, Host, line, progress
from test_web import managed_running_job
from test_web_history import LocalRpcSsh

from gpuops.control import RemoteTarget
from gpuops.models import JobStatus, JobSummary
from gpuops.transport import SshWorkerTransport
from gpuops.web.app import create_app
from gpuops.web.control_provider import ControlDashboardProvider
from gpuops.web.log_eta import LogEtaCollector
from gpuops.web.provider import DemoProvider
from gpuops.web.recent import RecentCompute

A = RemoteTarget("gpu01", "gpu01")
B = RemoteTarget("gpu02", "gpu02")


def point(at, flops, **extra):
    return {
        "phase": "train",
        "precision": "bf16",
        "observed_at": (NOW + timedelta(seconds=at)).isoformat(),
        "flops": flops * 1e12,
        "elapsed_seconds": 72000 + at,
        "tflops_per_second": flops / (72000 + at),
        **extra,
    }


def test_long_stage_slowdown_uses_adjacent_windows_not_the_lifetime_mean():
    window = RecentCompute()
    for t in range(0, 601, 30):
        row = point(t, (72000 + min(t, 300)) * 71 + max(0, t - 300) * 35.5)
        window.add(row)
        window.add(row)
    now = NOW + timedelta(seconds=600)
    assert row["tflops_per_second"] == pytest.approx(70.85, abs=0.01)
    assert window.view(now, 142) == {
        "seconds": 300,
        "tflops_per_second": 35.5,
        "mfu_percent": 25,
        "drop_percent": 50,
        "trend": [35.5] * 10,
    }
    assert "mfu_percent" not in window.view(now, None)
    assert window.view(now + timedelta(seconds=91), 142) is None


def test_irregular_intervals_and_uncapped_recent_mfu():
    window = RecentCompute()
    window.add(point(0, 10))
    window.add(point(90, 5410))
    assert window.view(NOW + timedelta(seconds=90), 40) is None
    window.add(point(120, 5770))
    assert window.view(NOW + timedelta(seconds=120), 40) == {
        "seconds": 120,
        "tflops_per_second": 48,
        "mfu_percent": 120,
        "trend": [60, 12],
    }


@pytest.mark.parametrize(
    "last",
    [
        {"phase": "eval"},
        {"precision": "fp16"},
        {"elapsed_seconds": 10},
        {"elapsed_seconds": 72100},
        {"flops": 1},
        {"observed_at": NOW.isoformat()},
    ],
)
def test_reset_or_different_segment_cannot_contribute_to_recent_rate(last):
    window = RecentCompute()
    for t in range(0, 121, 30):
        window.add(point(t, 1000 + 10 * t))
    assert window.view(NOW + timedelta(seconds=120), 100)
    window.add({**point(150, 2500), **last})
    assert window.view(NOW + timedelta(seconds=150), 100) is None


def test_same_name_new_epoch_with_growing_counters_and_sampling_gaps():
    window = RecentCompute()
    window.add(point(0, 10, elapsed_seconds=10))
    for at in (30, 60, 90, 120):
        window.add(point(at, 100 + at, elapsed_seconds=at - 5))
    assert window.view(NOW + timedelta(seconds=120), None) is None
    window.add(point(150, 250, elapsed_seconds=145))
    assert window.view(NOW + timedelta(seconds=150), None)["tflops_per_second"] == 1
    window.add(point(250, 350, elapsed_seconds=245))
    assert window.view(NOW + timedelta(seconds=250), None) is None


def test_live_overview_matches_job_and_does_not_poll_each_job(tmp_path):
    host = Host(tmp_path, cards=2, shared=True)
    details = host.details(progress(10, ago=100), progress(), "private log", line())
    ssh = LocalRpcSsh({"gpu01": host.rpc})
    clock = [0]
    provider = ControlDashboardProvider(
        DemoProvider(),
        SshWorkerTransport(ssh=ssh),
        targets=[A],
        clock=lambda: NOW + timedelta(seconds=clock[0]),
        monotonic=lambda: clock[0],
    )
    with TestClient(create_app(provider)) as client:
        assert client.get("/api/v1/queue").is_success
        r = client.get("/api/v1/running")
        (server,) = r.json()["servers"]
        (job,) = server["jobs"]
        assert server["online"] and server["sampled_at"] == NOW.isoformat()
        assert job["report_status"] == "ok"
        assert job["gpu_uuids"] == {"0": "GPU-0", "1": "GPU-1"}
        assert job["gpus"] == [0, 1] and not job["exclusive"]
        assert job["progress"] == details["progress"]
        for key in ("phase", "mfu_percent", "tflops_per_second", "peak_tflops", "allows_sharing"):
            assert job["compute"][key] == details["compute"][key]
        assert job["compute"]["mfu_percent"] == 25
        assert "recent" not in job
        assert all(
            key not in r.text
            for key in [
                "command",
                "train.py",
                "private log",
                "phases",
                "lease_token",
                "environment",
            ]
        )
        end = NOW + timedelta(seconds=details["progress"]["eta_seconds"])
        assert job["eta"]["end_at"] == end.isoformat() and job["eta"]["scope"] == "phase"
        clock[0] = 10
        assert client.get("/api/v1/running").json()["servers"][0]["jobs"][0]["eta"] == job["eta"]
        assert [p["method"] for _, p in ssh.calls] == ["list", "watch"]
        for t in range(30, 121, 30):
            clock[0] = t
            host.rpc.clock = provider.clock
            host.details(line(ago=-t, flops=7.1e16 + t * 71e12, elapsed_seconds=2000 + t))
            result = client.get("/api/v1/running").json()
        assert result["servers"][0]["jobs"][0]["recent"] == {
            "seconds": 120,
            "trend": [71] * 4,
            "tflops_per_second": 71,
            "mfu_percent": 50,
        }
        assert [p["method"] for _, p in ssh.calls] == ["list", "watch"] * 5


class Fleet:
    def __init__(self):
        self.seconds = 0
        job = managed_running_job()
        job.launch.started_at = NOW - timedelta(hours=1)
        self.jobs = {"gpu01": [job], "gpu02": []}
        self.calls = []
        self.offline = set()
        self.stall = {}
        self.watch_error = False
        self.metrics = {
            "progress": {
                "phase": "train",
                "current": 1,
                "total": 4,
                "observed_at": NOW.isoformat(),
                "eta_seconds": 180,
            },
            "compute": point(0, 1e4),
            "working_directory": "private",
        }
        self.provider = ControlDashboardProvider(
            DemoProvider(), self, [A, B], clock=self.now, monotonic=lambda: self.seconds
        )

    def now(self):
        return NOW + timedelta(seconds=self.seconds)

    async def list_summaries(self, target, *, statuses):
        self.calls.append(("list", target.server_id))
        if target.server_id in self.offline:
            raise ConnectionError("private location")
        if target.server_id in self.stall:
            await self.stall[target.server_id].wait()
        return [JobSummary.from_record(r) for r in self.jobs[target.server_id]]

    async def watch(self, target, run_ids, *, metrics):
        self.calls.append(("watch", target.server_id))
        assert metrics
        if self.watch_error:
            raise TimeoutError("private error")
        jobs = {r.run_id: r for r in self.jobs[target.server_id] if r.run_id in run_ids}
        return {
            "worker": {"ready": True},
            "jobs": jobs,
            "observations": {
                k: {
                    "metrics": self.metrics,
                    "result": {"path": "private"},
                    "health": {"status": "possibly_stalled", "message": "private"},
                }
                for k in jobs
            },
        }

    async def a(self):
        return (await self.provider.get_running())["servers"][0]


def test_concurrent_tabs_share_a_batch_and_do_not_wait_on_a_slow_host():
    async def scenario():
        f = Fleet()
        f.jobs["gpu01"] += [
            managed_running_job().model_copy(update={"run_id": f"run-{i}"}) for i in range(11)
        ]
        f.stall["gpu02"] = asyncio.Event()
        p = f.provider
        q = asyncio.create_task(p.get_queue())
        results = await asyncio.gather(*(p.get_running() for _ in range(8)))
        assert not q.done()
        for result in results:
            a, b = result["servers"]
            assert len(a["jobs"]) == 12 and a["online"]
            assert b["loading"] and not b["jobs"]
        f.stall["gpu02"].set()
        await q
        await p.get_running()
        assert sorted(f.calls) == [("list", "gpu01"), ("list", "gpu02"), ("watch", "gpu01")]
        f.seconds = 29
        await p.get_running()
        assert f.calls.count(("watch", "gpu01")) == 1
        f.seconds = 30
        await asyncio.gather(*(p.get_running() for _ in range(8)))
        assert f.calls.count(("watch", "gpu01")) == 2

    asyncio.run(scenario())


def test_offline_recovery_sampling_error_and_stale_reports():
    async def scenario():
        f = Fleet()
        initial = await f.a()
        assert "private" not in json.dumps(initial)
        assert initial["jobs"][0]["health"] == {"status": "possibly_stalled"}
        f.seconds = 30
        f.offline.add("gpu01")
        a = await f.a()
        assert not a["online"] and not a["loading"]
        assert a["sampled_at"] == initial["sampled_at"]
        assert a["jobs"][0]["compute"]["stale"]
        assert not a["jobs"][0]["eta"]["end_at"]
        assert "private" not in json.dumps(a)
        f.offline.clear()
        f.watch_error = True
        f.seconds = 60
        a = await f.a()
        assert a["online"] and a["jobs"][0]["report_status"] == "error"
        assert a["jobs"][0]["progress"]["stale"] and "private" not in json.dumps(a)
        f.seconds = 90
        f.watch_error = False
        assert (await f.a())["jobs"][0]["report_status"] == "ok"
        f.seconds = 601
        job = (await f.a())["jobs"][0]
        assert job["compute"]["stale"] and job["progress"]["stale"]
        assert "eta_seconds" not in job["progress"] and not job["eta"]["end_at"]
        assert "recent" not in job
        f.seconds = 631
        f.jobs["gpu01"].clear()
        assert not (await f.a())["jobs"]

    asyncio.run(scenario())


def test_no_carryover_for_new_launch_and_no_queued_experiments():
    async def scenario():
        f = Fleet()
        await f.a()
        f.seconds = 15
        original = f.jobs["gpu01"][0]
        f.jobs["gpu01"] = [
            original.model_copy(
                update={"launch": original.launch.model_copy(update={"started_at": NOW})}
            ),
            original.model_copy(update={"run_id": "queue", "status": JobStatus.QUEUED}),
            original.model_copy(update={"run_id": "new", "status": JobStatus.STARTING}),
        ]
        new, starting = (await f.a())["jobs"]
        assert new["report_status"] == "pending" and "compute" not in new
        assert starting["status"] == "starting" and "compute" not in starting
        assert datetime.fromisoformat(new["started_at"]) == NOW

    asyncio.run(scenario())


def test_demo_overview_has_realistic_aggregated_and_missing_fields():
    with TestClient(create_app()) as client:
        data = client.get("/api/v1/running").json()
        rows = [j for server in data["servers"] for j in server["jobs"]]
        assert len(rows) == 3 and "command" not in json.dumps(data)
        assert rows[0]["recent"]["seconds"] == 300
        assert rows[-1]["report_status"] == "none"


def test_existing_managed_log_sample_primes_recent_without_an_extra_read(tmp_path):
    host = Host(tmp_path, cards=2)
    host.details(progress(10, ago=100), progress(), line())
    ssh = LocalRpcSsh({"gpu01": host.rpc})
    collector = LogEtaCollector()
    log = "never return this path"
    content = "\n".join(
        [
            line(ago=500, elapsed_seconds=1500, flops=100),
            line(ago=305, phase="validation", flops=500),
            *(
                line(ago=t, elapsed_seconds=2000 - t, flops=7.1e16 - t * 71e12)
                for t in range(300, -1, -30)
            ),
            "GPUOPS_COMPUTE {",
            line(ago=-20, elapsed_seconds=5),
        ]
    )
    collector._cache[A] = (
        time.monotonic(),
        [],
        {
            "sampled_at": NOW.timestamp(),
            "processes": [{"run_id": "run", "pid": 1, "start_time_ticks": 12, "paths": [log]}],
            "logs": {log: {"content": content}},
        },
    )

    class Snapshot(DemoProvider):
        async def get_process_etas(self):
            return {
                "servers": [
                    {
                        "id": A.server_id,
                        "processes": [
                            {"pid": 1, "start_time_ticks": ticks, "eta": {}} for ticks in (12, 13)
                        ],
                    }
                ]
            }

    provider = ControlDashboardProvider(
        Snapshot(),
        SshWorkerTransport(ssh=ssh),
        targets=[A],
        clock=lambda: NOW,
        overview_logs=collector,
    )
    with TestClient(create_app(provider)) as client:
        response = client.get("/api/v1/running")
        row = response.json()["servers"][0]["jobs"][0]
        assert row["recent"] == {
            "tflops_per_second": 71,
            "mfu_percent": 50,
            "trend": [71] * 10,
            "seconds": 300,
        }
        assert log not in response.text
        valid, reused = client.get("/api/v1/process-etas").json()["servers"][0]["processes"]
        assert valid["eta"]["end_at"] == row["eta"]["end_at"]
        assert not reused["eta"]
        assert [request["method"] for _, request in ssh.calls] == ["list", "watch"]


def test_cold_start_never_bridges_other_phases_or_old_launches():
    window = RecentCompute()
    window.add(point(0, 1000, elapsed_seconds=180))
    logs = "\n".join(
        [
            line(
                ago=t,
                flops=(1000 - t) * 1e12,
                elapsed_seconds=180 - t,
                phase="eval" if t == 90 else "train",
            )
            for t in range(150, 0, -30)
        ]
    )
    window.seed(logs, NOW - timedelta(hours=1))
    assert window.view(NOW, 71) is None
    earlier = RecentCompute()
    earlier.add(point(0, 1000, elapsed_seconds=60))
    earlier.seed(logs.replace("eval", "train"), NOW - timedelta(seconds=60))
    assert earlier.view(NOW, 71) is None


def test_coverage_and_errors_distinguish_no_work_from_missing_evidence():
    async def scenario():
        f = Fleet()
        for step, status in enumerate(("partial", "unavailable", "none")):
            f.seconds = 30 * step
            f.metrics = {"report_status": status}
            job = (await f.a())["jobs"][0]
            assert job["report_status"] == status and "compute" not in job
            assert job["eta"]["source_kind"] == "submitted"
        f.metrics = {
            "progress": {
                "current": 1,
                "total": 5,
                "phase": "train",
                "observed_at": NOW.isoformat(),
                "eta_status": "invalid_record",
            }
        }
        f.seconds = 90
        job = (await f.a())["jobs"][0]
        assert job["progress"]["current"] == 1
        assert not job["eta"]["end_at"]

    asyncio.run(scenario())


def test_warm_window_matches_worker_for_colored_logs_and_fractional_counters():
    curve = RecentCompute()
    curve.add(point(0, 10000, elapsed_seconds=2000.0))
    records = [
        line(ago=t, phase="train", elapsed_seconds=2000.0001 - t, flops=(10000 - t * 20) * 1e12)
        for t in (120, 90, 60, 30, 0)
    ]
    curve.seed("\n".join("\x1b[34m" + row + "\x1b[0m" for row in records), NOW - timedelta(hours=1))
    assert curve.view(NOW, None)["seconds"] == 120


@pytest.mark.parametrize("after, drop", [(49.7, 30.0), (49.71, None)])
def test_decline_threshold_is_inclusive(after, drop):
    window = RecentCompute()
    for t in range(0, 601, 30):
        window.add(point(t, 710 + min(300, t) * 71 + max(0, t - 300) * after))
    assert window.view(NOW + timedelta(seconds=600), None).get("drop_percent") == drop
