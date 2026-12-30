"""Advice for memory-blocked jobs. Only total memory can prove that waiting is futile."""

from datetime import datetime, timedelta, timezone

import pytest

from gpuops import __version__
from gpuops.core.resources import GpuResource, ServerResourceSnapshot
from gpuops.models import JobSpec
from gpuops.worker.rpc import RPC_API_VERSION, WorkerRpc

NOW = datetime(2026, 9, 20, 10, 0, tzinfo=timezone.utc)
TOTAL = 24576


def card(index=0, *, total=TOTAL, used=0, processes=0, **fields):
    return GpuResource(
        index=index,
        uuid=f"GPU-{index}",
        memory_total_mib=total,
        memory_used_mib=used,
        utilization_percent=50 if processes else 0,
        process_count=processes,
        idle=not processes,
        **fields,
    )


def busy(index=0, *, total=TOTAL):
    return card(index, total=total, used=total - 4000, processes=1)


def unsampled(index=0):
    return GpuResource(index=index, uuid=f"GPU-{index}", idle=False, error="probe timed out")


def job(**resources):
    return JobSpec(
        id="train",
        project="tests",
        command=["true"],
        working_directory="/work",
        resources={"host": "gpu01", **resources},
    )


@pytest.fixture
def explain(tmp_path):
    def run(cards, **resources):
        snapshot = ServerResourceSnapshot(server_id="gpu01", sampled_at=NOW, gpus=cards)
        rpc = WorkerRpc(
            tmp_path,
            server_id="gpu01",
            clock=lambda: NOW,
            readiness_probe=lambda: (True, "ready"),
            resource_probe=type("Probe", (), {"snapshot": lambda self: snapshot})(),
        )
        rpc.queue.enqueue(job(**resources), run_id="waiting", now=NOW)
        before = rpc.queue.list()
        response = rpc.handle(
            {
                "api_version": RPC_API_VERSION,
                "release": __version__,
                "method": "show",
                "params": {"run_id": "waiting", "explain": True},
                "request_id": "request",
            }
        )
        assert rpc.queue.list() == before
        return response["result"]["explanation"]

    return run


SHARED = {"exclusive": False}


@pytest.mark.parametrize(
    ("cards", "resources", "code", "action", "too_small"),
    [
        # A single shared card. The boundary is the card's total memory.
        ([busy()], {**SHARED, "memory_mib": TOTAL}, "insufficient_free_memory", "wait", None),
        (
            [busy()],
            {**SHARED, "memory_mib": TOTAL + 1},
            "insufficient_free_memory",
            "adjust_resources",
            [0],
        ),
        # Waiting for an occupied card is just as futile when it is too small.
        ([busy()], {"memory_mib": TOTAL + 1}, "gpu_occupied", "adjust_resources", [0]),
        ([busy()], {"memory_mib": 12000}, "gpu_occupied", "wait", None),
        # An idle card without any holder gives no evidence that memory will be released.
        (
            [card(used=16000)],
            {"memory_mib": 12000},
            "insufficient_free_memory",
            "inspect_gpu_status",
            None,
        ),
        # Automatic selection can use the larger card. Explicit selection cannot.
        (
            [busy(0, total=12000), busy(1)],
            {**SHARED, "memory_mib": 20000},
            "insufficient_free_memory",
            "wait",
            [0],
        ),
        (
            [busy(0, total=12000), card(1)],
            {**SHARED, "gpus": [0], "memory_mib": 20000},
            "insufficient_free_memory",
            "adjust_resources",
            [0],
        ),
        # Multi-GPU requests need enough suitable cards at once.
        (
            [busy(0, total=12000), busy(1)],
            {**SHARED, "gpu_count": 2, "memory_mib": 20000},
            "insufficient_free_memory",
            "adjust_resources",
            [0],
        ),
        (
            [card(0), busy(1)],
            {**SHARED, "gpu_count": 2, "memory_mib": 20000},
            "insufficient_free_memory",
            "wait",
            None,
        ),
        # Mixed blockers: the idle small card never fits, but the busy one will.
        ([card(0, total=12000), busy(1)], {"memory_mib": 20000}, "unknown", "wait", [0]),
        # Unknown totals may still fit. They cannot rescue a request already ruled out.
        ([unsampled()], {"memory_mib": 99999}, "unknown", "inspect_gpu_status", None),
        (
            [busy(0, total=12000), unsampled(1)],
            {**SHARED, "memory_mib": 20000},
            "unknown",
            "inspect_gpu_status",
            [0],
        ),
        (
            [busy(0, total=12000), unsampled(1)],
            {**SHARED, "gpu_count": 2, "memory_mib": 20000},
            "unknown",
            "adjust_resources",
            [0],
        ),
        (
            [card(0, total=12000, sampled_at=NOW - timedelta(hours=1))],
            {"memory_mib": 20000},
            "unknown",
            "inspect_gpu_status",
            None,
        ),
        ([], {"memory_mib": 20000}, "unknown", "inspect_gpu_status", None),
        # Too few cards is not a memory problem.
        (
            [busy(0, total=12000)],
            {**SHARED, "gpu_count": 2, "memory_mib": 20000},
            "unknown",
            "inspect_gpu_status",
            [0],
        ),
        (
            [busy(0, total=12000)],
            {**SHARED, "gpus": [0, 7], "memory_mib": 20000},
            "unknown",
            "adjust_resources",
            [0],
        ),
    ],
)
def test_memory_advice_follows_total_memory(explain, cards, resources, code, action, too_small):
    result = explain(cards, **resources)
    assert (result["code"], result["next_action"]) == (code, action)
    assert result["waiting"] is True
    assert result["details"].get("insufficient_total_memory_gpu_indices") == too_small
