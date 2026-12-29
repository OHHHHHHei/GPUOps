"""Exercise GPU holds through the real RPC, queue, scheduler and Worker with fake GPUs."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import timedelta
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from gpuops import __version__
from gpuops.config import ServerTarget
from gpuops.control import RemoteTarget
from gpuops.core.holds import hold_option
from gpuops.core.resources import GpuGroupMemory, GpuResource, ServerResourceSnapshot
from gpuops.core.scheduler import Scheduler
from gpuops.models import JobSpec, JobStatus, LaunchInfo, utc_now
from gpuops.monitor import ServerResult
from gpuops.monitor.remote import COLLECTOR_SCRIPT
from gpuops.ssh import SSHResult
from gpuops.transport import SshWorkerTransport
from gpuops.web import LiveProvider, create_app
from gpuops.web.control_provider import ControlDashboardProvider
from gpuops.worker.holds import Holder, HoldManager
from gpuops.worker.rpc import RPC_API_VERSION, WorkerRpc
from gpuops.worker.service import Worker
from gpuops.worker.supervisor_records import ProcessIdentity

SPEC = dict(server_id="lab", gpu_index=1, gpu_uuid="GPU-1", minutes=30, memory_mib=16384)


def card(index=1, *, used=256, processes=0, group=None, **kwargs):
    return GpuResource(
        index=index,
        uuid=f"GPU-{index}",
        memory_total_mib=24576,
        memory_used_mib=used,
        process_count=processes,
        group_memory=[group] if group else [],
        utilization_percent=0,
        idle=not processes and used <= 640,
        **kwargs,
    )


class Probe:
    server_id = "lab"

    def __init__(self):
        self.now = utc_now()
        self.cards = [card()]
        self.lag = 0

    def snapshot(self, ago=0):
        at = self.now - timedelta(seconds=ago + self.lag)
        return ServerResourceSnapshot(
            server_id=self.server_id,
            sampled_at=at,
            gpus=[c.model_copy(update={"sampled_at": at}) for c in self.cards],
        )

    def confirmation_samples(self):
        return self.snapshot(5), self.snapshot()


def request(rpc, params=SPEC, method="gpu_hold"):
    return rpc.handle(
        dict(api_version=RPC_API_VERSION, release=__version__, method=method, params=params)
    )


def release(rpc, hold):
    return request(rpc, dict(server_id="lab", gpu_index=1, hold_id=hold["id"]), "release_gpu_hold")


@pytest.fixture
def rpc(tmp_path):
    probe = Probe()
    return WorkerRpc(
        tmp_path,
        server_id="lab",
        resource_probe=probe,
        clock=lambda: probe.now,
        readiness_probe=lambda: (True, "ready"),
    )


@pytest.fixture
def manager(rpc, monkeypatch):
    manager = HoldManager(rpc.queue, rpc.resource_probe, clock=rpc.clock)
    manager.launches = []

    def launch(hold):
        assert manager.store.read()[1].expires_at == hold.expires_at
        child = Holder(Mock(), ProcessIdentity(125, 125, 32, "boot"), hold.gpu_uuid, True)
        child.process.poll.return_value = None
        manager.launches.append(child)
        return child

    monkeypatch.setattr(Holder, "start", launch)
    return manager


def enqueue(rpc, *, exact=None, run="train", shared=False, memory=18000):
    spec = JobSpec(
        id=run,
        project="tests",
        command=["unused"],
        working_directory="/work",
        resources=dict(host="lab", gpus=exact, exclusive=not shared, memory_mib=memory),
    )
    return rpc.queue.enqueue(spec, now=rpc.clock(), run_id=run)


def worker(rpc, manager):
    scheduler = Scheduler(
        rpc.queue,
        rpc.resource_probe,
        server_id="lab",
        worker_id="worker",
        clock=rpc.clock,
        confirmation_provider=manager,
        preferred_gpus=manager.children,
    )
    launcher = Mock()
    launcher.poll.return_value = None

    def launch(job):
        for index in job.allocation.gpu_indices:
            assert index not in manager.children
        return LaunchInfo(pid=200, started_at=rpc.clock())

    launcher.start.side_effect = launch
    return Worker(rpc.queue, scheduler, launcher, holds=manager)


def test_request_needs_fresh_idle_unowned_card_and_valid_limits(rpc):
    for invalid in (
        dict(server_id="another"),
        dict(gpu_uuid="GPU-other"),
        dict(gpu_index=3),
        dict(minutes=31),
        dict(minutes=0),
        dict(minutes=True),
        dict(minutes=1.5),
        dict(memory_mib=0),
        dict(memory_mib=24576),
        dict(after_run_id="not-mine"),
    ):
        assert not request(rpc, SPEC | invalid)["ok"]
    rpc.resource_probe.lag = 90
    assert not request(rpc)["ok"]
    rpc.resource_probe.lag = 0
    rpc.resource_probe.cards = [card(processes=1)]
    assert not request(rpc)["ok"]
    assert not (rpc.state_root / "gpu-holds.json").exists()


def test_duplicate_request_keeps_deadline_and_release_targets_only_one_hold(rpc, manager):
    hold = request(rpc)["result"]["hold"]
    assert hold["status"] == "pending" and "expires_at" not in hold
    manager.advance(set())
    deadline = manager.store.read()[1].expires_at
    assert deadline == rpc.clock() + timedelta(minutes=30)
    rpc.resource_probe.now += timedelta(minutes=29)
    assert request(rpc)["error"]["code"] == "hold_conflict"
    assert not release(rpc, {"id": "older"})["ok"]
    manager.advance(set())
    assert manager.store.read()[1].status == "holding"
    assert manager.store.read()[1].expires_at == deadline
    rpc.resource_probe.now = deadline
    manager.advance(set())
    assert not manager.store.read() and not manager.children
    assert len(manager.launches) == 1
    manager.launches[0].process.stdin.close.assert_called_once()
    assert release(rpc, hold)["result"]["hold"] is None


def test_early_release_before_and_after_allocation(rpc, manager):
    hold = request(rpc)["result"]["hold"]
    assert release(rpc, hold)["result"]["hold"] is None
    manager.advance(set())
    assert not manager.launches
    new = request(rpc)["result"]["hold"]
    assert not release(rpc, hold)["ok"]
    manager.advance(set())
    assert release(rpc, new)["result"]["hold"]["status"] == "releasing"
    manager.advance(set())
    assert len(manager.launches) == 1 and not manager.store.read() and not manager.children


def test_armed_hold_waits_for_its_job_and_an_idle_post_finish_sample(rpc, manager):
    enqueue(rpc, exact=[1])
    w = worker(rpc, manager)
    assert w.tick().started == ["train"]
    running = rpc.queue.get("train")
    assert hold_option(card(processes=1), [running], "lab") == {
        "hold_allowed": "after",
        "after_run_id": "train",
    }
    assert not request(rpc)["ok"]
    assert not request(rpc, SPEC | {"after_run_id": "other"})["ok"]
    after = SPEC | {"after_run_id": "train"}
    hold = request(rpc, after)["result"]["hold"]
    assert hold["status"] == "armed"
    rpc.resource_probe.now += timedelta(hours=3)
    w.tick()
    assert not manager.launches
    assert release(rpc, hold)["result"]["hold"] is None
    assert rpc.queue.get("train") == running
    request(rpc, after)
    rpc.queue.transition("train", JobStatus.SUCCEEDED, now=rpc.clock(), exit_code=0)
    rpc.resource_probe.lag = 5
    w.tick()
    assert manager.store.read()[1].status == "pending" and not manager.launches
    rpc.resource_probe.lag = 0
    w.tick()
    assert manager.store.read()[1].expires_at == rpc.clock() + timedelta(minutes=30)
    assert len(manager.launches) == 1


def test_cancelled_predecessor_does_not_start_a_holder(rpc, manager):
    enqueue(rpc, exact=[1])
    w = worker(rpc, manager)
    w.tick()
    assert request(rpc, SPEC | {"after_run_id": "train"})["ok"]
    rpc.queue.transition("train", JobStatus.CANCEL_REQUESTED, now=rpc.clock())
    manager.advance(set())
    assert manager.store.read()[1].status == "failed" and not manager.launches


def test_late_arrival_or_stale_request_never_takes_a_later_idle_slot(rpc, manager):
    for late in (False, True):
        original = request(rpc)["result"]["hold"]
        if late:
            rpc.resource_probe.now += timedelta(minutes=1)
        else:
            rpc.resource_probe.cards = [card(processes=1)]
        manager.advance(set())
        rpc.resource_probe.cards = [card()]
        manager.advance(set())
        assert manager.store.read()[1].status == "failed" and not manager.launches
        release(rpc, original)


def test_worker_restart_does_not_renew_or_adopt_lost_holder(rpc, manager):
    request(rpc)
    manager.advance(set())
    replacement = HoldManager(rpc.queue, rpc.resource_probe, clock=rpc.clock)
    replacement.advance(set())
    assert replacement.store.read()[1].status == "failed"
    assert len(manager.launches) == 1 and not replacement.children


@pytest.mark.parametrize("shared", [False, True])
def test_job_reclaims_exact_holder_without_faking_the_observed_sample(rpc, manager, shared):
    group = GpuGroupMemory(pgid=125, leader_start_ticks=32, boot_id="boot", memory_mib=16500)
    w = worker(rpc, manager)
    request(rpc)
    w.tick()
    rpc.resource_probe.cards = [card(0), card(used=16800, processes=1, group=group)]
    w.tick()
    enqueue(rpc, shared=shared)
    assert w.tick().started == ["train"]
    assert rpc.queue.get("train").allocation.gpu_indices == [1]
    assert rpc.resource_probe.snapshot().gpus[1].memory_used_mib == 16800
    assert not manager.children and not manager.store.read()
    manager.launches[0].process.wait.assert_called_once()


def test_other_process_or_pid_reuse_never_gets_reclaimed(rpc, manager):
    request(rpc)
    manager.advance(set())
    w = worker(rpc, manager)
    enqueue(rpc, exact=[1])
    for ticks, count in ((33, 1), (32, 2)):
        group = GpuGroupMemory(pgid=125, leader_start_ticks=ticks, boot_id="boot", memory_mib=16500)
        rpc.resource_probe.cards = [card(used=16700, processes=count, group=group)]
        assert not w.tick().leased
    assert 1 in manager.children
    manager.launches[0].process.stdin.close.assert_not_called()


def test_real_job_precedes_pending_hold(rpc, manager):
    request(rpc)
    enqueue(rpc, exact=[1])
    assert worker(rpc, manager).tick().started == ["train"]
    assert not manager.children and not manager.store.read()
    assert not manager.launches


def test_handoff_waits_for_process_exit_and_honors_explicit_pinning(rpc, manager):
    request(rpc)
    manager.advance(set())
    held = manager.children[1]
    held.process.wait.side_effect = subprocess.TimeoutExpired("holder", 1)
    rpc.resource_probe.cards = [card(0), card()]
    w = worker(rpc, manager)
    enqueue(rpc, exact=[0], run="other")
    assert w.tick().started == ["other"]
    assert manager.children[1] is held
    enqueue(rpc, exact=[1])
    result = w.tick()
    assert "train" in result.errors and not result.started
    assert rpc.queue.get("train").status == JobStatus.LEASED
    assert 1 in manager.children


def test_web_posts_hit_only_selected_worker_and_refresh_the_live_snapshot(
    rpc, monkeypatch, tmp_path
):
    monkeypatch.setenv("HOME", str(tmp_path))
    # Run the same standard-library cache reader used by the SSH monitor.
    home = tmp_path / ".local/state/gpuops"
    home.mkdir(parents=True)
    local = WorkerRpc(
        home,
        server_id="lab",
        resource_probe=rpc.resource_probe,
        clock=rpc.clock,
        readiness_probe=lambda: (True, "ready"),
    )
    gpu = local.resource_probe.snapshot().gpus[0]
    raw = {
        "index": gpu.index,
        "uuid": gpu.uuid,
        "memory.total": 24576,
        "memory.used": 256,
        "utilization.gpu": 0,
        "processes": [],
        "sampled_at": gpu.sampled_at.isoformat(),
        **hold_option(gpu, [], "lab"),
    }
    (home / "gpu-sample.json").write_text(
        json.dumps(
            {
                "snapshot": local.resource_probe.snapshot().model_dump(mode="json"),
                "previous": None,
                "error_code": None,
                "data": {"collected_at": local.clock().isoformat(), "gpus": [raw]},
            }
        )
    )

    class LocalMonitor:
        async def collect_all(self):
            data = json.loads(subprocess.check_output([sys.executable, "-c", COLLECTOR_SCRIPT]))
            return [ServerResult(ServerTarget("lab", "Lab", "example"), True, data=data)]

    class LocalRpc:
        async def run_command(self, host, args, *, stdin, timeout_seconds):
            assert host == "example"
            return SSHResult(host, 0, json.dumps(local.handle_json(stdin)), "", 0)

    provider = ControlDashboardProvider(
        LiveProvider(LocalMonitor()),
        SshWorkerTransport(ssh=LocalRpc()),
        targets=[RemoteTarget("lab", "example")],
    )
    with TestClient(create_app(provider)) as client:

        def current():
            return client.get("/api/v1/snapshot").json()["servers"][0]["gpus"][0]

        assert current()["hold_allowed"] == "now" and current()["uuid"] == "GPU-1"
        uri = "/api/v1/gpu-holds"
        assert client.post(uri, json=SPEC | {"minutes": 31}).status_code == 422
        assert client.post(uri, json=SPEC | {"server_id": "missing"}).status_code == 409
        response = client.post(uri, json=SPEC)
        assert response.status_code == 200
        hold = response.json()["hold"]
        assert current()["hold"] == hold
        assert client.post(uri, json=SPEC).status_code == 409
        release_params = {"server_id": "lab", "gpu_index": 1, "hold_id": hold["id"]}
        assert client.post(uri + "/release", json=release_params).json() == {"hold": None}
        assert current()["hold"] is None


def test_later_shared_lease_does_not_drop_the_original_handoff(rpc, manager):
    enqueue(rpc, exact=[1], shared=True, memory=4096)
    w = worker(rpc, manager)
    assert w.tick().started == ["train"]
    assert request(rpc, SPEC | {"after_run_id": "train"})["ok"]
    rpc.resource_probe.now += timedelta(seconds=5)
    enqueue(rpc, exact=[1], run="second", shared=True, memory=4096)
    assert w.tick().started == ["second"]
    assert manager.store.read()[1].status == "armed"
    assert not manager.launches
    rpc.queue.transition("second", JobStatus.SUCCEEDED, now=rpc.clock(), exit_code=0)
    rpc.queue.transition("train", JobStatus.SUCCEEDED, now=rpc.clock(), exit_code=0)
    w.tick()
    assert len(manager.launches) == 1


def test_bad_gpu_sample_does_not_resurrect_a_released_hold():
    provider = LiveProvider(monitor=Mock())
    target = ServerTarget("lab", "Lab", "fake")

    def collect(gpu):
        return provider._preserve_and_remember_card_data(
            ServerResult(target, True, data={"gpus": [gpu | {"index": 1}]})
        ).data["gpus"][0]

    collect({"hold": {"status": "holding"}, "memory.total": 24576})
    rendered = collect({"error": "telemetry unavailable"})
    assert "hold" not in rendered and rendered["memory.total"] == 24576
