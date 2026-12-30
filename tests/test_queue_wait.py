"""Durable, sampled delay evidence from actual scheduler ticks with fake devices."""

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

from gpuops.config import SchedulerSettings
from gpuops.control import RemoteTarget
from gpuops.core import queue_wait
from gpuops.core.resources import GpuResource, ServerResourceSnapshot
from gpuops.core.scheduler import Scheduler
from gpuops.history import RecapPage
from gpuops.models import JobSpec, JobStatus, LaunchInfo
from gpuops.recap import collect_recap
from gpuops.worker.rpc import WorkerRpc

START = datetime(2026, 12, 1, tzinfo=timezone.utc)


def card(index=0, *, busy=False, free=24000):
    return GpuResource(
        index=index,
        uuid=f"GPU-{index}",
        process_count=int(busy),
        utilization_percent=10 if busy else 0,
        memory_used_mib=24000 - free,
        memory_total_mib=24000,
        idle=not busy,
    )


class Lab:
    def __init__(self, root):
        self.now = START
        self.cards = []
        self.samples = 0
        self.rpc = WorkerRpc(
            root,
            server_id="test",
            clock=lambda: self.now,
            readiness_probe=lambda: (True, "ok"),
            resource_probe=self,
        )
        self.queue = self.rpc.queue
        self.restart()

    def restart(self):
        self.scheduler = Scheduler(
            self.queue,
            self,
            server_id="test",
            worker_id="worker",
            clock=lambda: self.now,
            settings=SchedulerSettings(idle_confirmation_delay_seconds=0),
        )

    def submit(self, run_id="run", **resources):
        spec = JobSpec(
            id="test",
            project="test",
            working_directory="/work",
            command=["train"],
            resources=resources,
        )
        return self.queue.enqueue(spec, run_id=run_id, now=self.now)

    def snapshot(self):
        self.samples += 1
        return ServerResourceSnapshot(
            server_id="test", sampled_at=self.now, healthy=True, gpus=self.cards
        )

    def tick(self, seconds, *cards):
        self.now = START + timedelta(seconds=seconds)
        self.cards = list(cards)
        return [lease.run_id for lease in self.scheduler.tick()]

    def wait(self, run_id="run"):
        details = self.rpc.show({"run_id": run_id, "explain": True})["explanation"]["details"]
        return details.get("queue_wait")

    async def recap_page(self, target, *, since, project, cursor, summary=False):
        return RecapPage.model_validate(
            self.rpc.recap({"since": since.isoformat(), "summary": summary})
        )


def test_wait_survives_launch_and_completion_and_recaps_only_covered_windows(tmp_path):
    lab = Lab(tmp_path)
    lab.submit(memory_mib=12000, exclusive=False)
    limited = card(busy=True, free=2000)
    assert lab.tick(0, limited) == []
    assert lab.tick(10, limited) == []
    assert lab.wait()["blocker_seconds"] == {"insufficient_free_memory": 10}
    assert lab.tick(20, card()) == ["run"]
    lab.queue.transition("run", JobStatus.STARTING, now=lab.now)
    lab.now += timedelta(seconds=6)
    lab.queue.transition(
        "run", JobStatus.RUNNING, launch=LaunchInfo(pid=1, started_at=lab.now), now=lab.now
    )
    assert lab.wait() == {"wait_seconds": 20, "blocker_seconds": {"insufficient_free_memory": 20}}
    lab.now += timedelta(seconds=40)
    lab.queue.transition("run", JobStatus.SUCCEEDED, exit_code=0, now=lab.now)
    lab.restart()
    assert lab.wait()["wait_seconds"] == 20  # No launch or runtime is charged as queued.
    for since in ("24h", "50s"):
        data = asyncio.run(
            collect_recap(
                lab,
                [RemoteTarget("test", "unused")],
                since=since,
                now=lab.now,
                state_root=tmp_path,
            )
        )
        assert not data["partial"]
        row = data["projects"][0]["jobs"][0]
        if since == "24h":
            assert row["queue_wait"] == lab.wait()
            assert data["totals"]["queue_wait"] == {
                "jobs": 1,
                "wait_seconds": 20,
                "blocker_seconds": {"insufficient_free_memory": 20},
            }
        else:
            assert "queue_wait" not in row and "queue_wait" not in data["totals"]


def test_blockers_share_one_interval_without_additional_samples_or_queue_rewrites(tmp_path):
    lab = Lab(tmp_path)
    lab.submit("first", gpus=[0])
    # Exact GPUs exclude the busy third device. The first job takes card 0 in this tick.
    queued = lab.submit(gpus=[0, 1])
    assert lab.tick(0, card(), card(1, busy=True), card(2, busy=True)) == ["first"]
    assert lab.tick(5, card(), card(1), card(2, busy=True)) == []
    assert lab.tick(10, card(), card(1), card(2, busy=True)) == []
    assert lab.samples == 6
    assert lab.queue.get("run") == queued
    assert not lab.wait("first")
    lab.queue.request_cancel("first", now=lab.now)
    assert lab.tick(15, card(), card(1), card(2, busy=True)) == ["run"]
    assert lab.wait() == {
        "wait_seconds": 15,
        "blocker_seconds": {"external_process+gpu_occupied": 5, "gpu_occupied": 10},
    }


def test_cancel_restart_and_missing_samples_are_not_charged_to_last_blocker(tmp_path):
    lab = Lab(tmp_path)
    lab.submit()
    for t in (0, 5, 10):
        lab.tick(t, card(busy=True))
    lab.restart()
    for t in (20, 25, 200, 205):
        lab.tick(t, card(busy=True))
    lab.queue.request_cancel("run", now=lab.now)
    lab.tick(210)
    assert lab.wait() == {
        "wait_seconds": 205,
        "blocker_seconds": {"external_process": 15},
        "unobserved_seconds": 190,
    }
    (lab.queue.root / "waits/run.json").write_text("{")
    assert lab.wait() is None


def test_output_and_confirmation_blockers_are_recorded_without_a_gpu_lease(tmp_path):
    lab = Lab(tmp_path)
    directory = tmp_path / "new"
    lab.submit(output_disk={"directory": str(directory), "min_free_mib": 1})
    lab.tick(0, card())
    directory.mkdir()
    lab.scheduler.gpu_ready = lambda _: False
    lab.tick(5, card())
    lab.scheduler.gpu_ready = None
    lab.scheduler.confirmation_provider = Mock(confirmation_samples=lambda: None)
    lab.tick(10)
    lab.scheduler.confirmation_provider = None
    assert lab.tick(15, card()) == ["run"]
    assert lab.wait()["blocker_seconds"] == {
        "output_disk_unavailable": 5,
        "cuda_unavailable": 5,
        "gpu_status_unavailable": 5,
    }


def test_observations_are_throttled_and_write_failure_cannot_stop_launch(tmp_path, monkeypatch):
    lab = Lab(tmp_path)
    lab.submit()
    write = Mock(wraps=queue_wait.atomic_write_bytes)
    monkeypatch.setattr(queue_wait, "atomic_write_bytes", write)
    for t in range(0, 80, 5):
        lab.tick(t, card(busy=True))
    assert write.call_count == 2
    waiting = lab.wait()
    assert waiting["as_of"] == (START + timedelta(seconds=65)).isoformat()
    assert waiting["wait_seconds"] == 65 and "unobserved_seconds" not in waiting
    write.side_effect = OSError("out of space")
    for t in range(80, 145, 5):
        lab.tick(t, card(busy=True))
    assert write.call_count == 3  # A full disk does not trigger retries on every tick.
    assert lab.tick(145, card()) == ["run"]
    assert lab.wait()["unobserved_seconds"] == 80


def test_missing_device_error_and_confirmation_are_distinct(tmp_path):
    lab = Lab(tmp_path)
    lab.submit(gpus=[2])
    assert lab.tick(0, card(1)) == []
    assert lab.tick(5, card(2).model_copy(update={"error": "unreadable"})) == []
    # Repeating the very same sample cannot confirm that the card is free.
    assert (
        lab.tick(10, card(2).model_copy(update={"sampled_at": START + timedelta(seconds=10)})) == []
    )
    assert lab.tick(15, card(2)) == ["run"]
    assert lab.wait()["blocker_seconds"] == {
        "gpu_not_found": 5,
        "gpu_status_unavailable": 5,
        "awaiting_confirmation": 5,
    }


def test_observer_exception_still_returns_the_granted_lease(tmp_path, monkeypatch):
    lab = Lab(tmp_path)
    lab.submit()
    monkeypatch.setattr(
        lab.scheduler._waits, "observe", Mock(side_effect=ValueError("observation"))
    )
    assert lab.tick(0, card()) == ["run"]
    assert lab.queue.get("run").status == JobStatus.LEASED
