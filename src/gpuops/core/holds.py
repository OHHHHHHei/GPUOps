"""Short, opt-in GPU handoffs. Only the Worker can start a holder."""

from __future__ import annotations

import fcntl
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import Field, TypeAdapter

from gpuops.contracts import RunId
from gpuops.core.capacity import records_on_gpu
from gpuops.core.resources import GpuResource
from gpuops.file_io import atomic_write_bytes
from gpuops.models import JobRecord, JobStatus, StrictModel


class HoldRequest(StrictModel):
    server_id: str = Field(min_length=1)
    gpu_index: int = Field(ge=0, strict=True)
    gpu_uuid: str = Field(min_length=1)
    memory_mib: int = Field(gt=0, strict=True)
    minutes: int = Field(default=30, ge=1, le=30, strict=True)
    after_run_id: RunId | None = None


class ReleaseRequest(StrictModel):
    server_id: str = Field(min_length=1)
    gpu_index: int = Field(ge=0, strict=True)
    hold_id: str = Field(min_length=1)


class GpuHold(HoldRequest):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    status: Literal["armed", "pending", "holding", "releasing", "failed"]
    created_at: datetime
    expires_at: datetime | None = None
    message: str | None = None


class HoldConflict(Exception):
    """The GPU or the request shown on the dashboard has changed."""


def hold_option(gpu: GpuResource, jobs: list[JobRecord], server_id: str) -> dict[str, str]:
    """Only an idle card or one specific, running GPUOps job is eligible."""
    if gpu.error or not gpu.uuid or not gpu.memory_total_mib:
        return {}
    owners = list(records_on_gpu(gpu.index, gpu.uuid, jobs, server_id=server_id, now=None))
    if not owners and gpu.can_allocate(1):
        return {"hold_allowed": "now"}
    if len(owners) == 1 and owners[0].status == JobStatus.RUNNING:
        return {"hold_allowed": "after", "after_run_id": owners[0].run_id}
    return {}


_HOLDS = TypeAdapter(dict[int, GpuHold])


class HoldStore:
    """One entry per card. RPC and Worker serialize changes, readers get an atomic snapshot."""

    def __init__(self, state: Path):
        self.path = state / "gpu-holds.json"

    def read(self) -> dict[int, GpuHold]:
        try:
            return _HOLDS.validate_json(self.path.read_bytes())
        except FileNotFoundError:
            return {}

    @contextmanager
    def edit(self) -> Iterator[dict[int, GpuHold]]:
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            holds = self.read()
            before = _HOLDS.dump_json(holds, exclude_none=True)
            yield holds
            updated = _HOLDS.dump_json(holds, exclude_none=True)
            if updated != before:
                if holds:
                    atomic_write_bytes(self.path, updated)
                else:
                    self.path.unlink(missing_ok=True)

    def create(
        self, request: HoldRequest, gpu: GpuResource, jobs: list[JobRecord], now: datetime
    ) -> GpuHold:
        if gpu.uuid != request.gpu_uuid or gpu.index != request.gpu_index:
            raise HoldConflict("GPU 身份已变更，请刷新后重试")
        option = hold_option(gpu, jobs, request.server_id)
        if not option or option.get("after_run_id") != request.after_run_id:
            raise HoldConflict("GPU 状态或作业已变化，请刷新后重试")
        limit = gpu.memory_total_mib if request.after_run_id else gpu.memory_free_mib
        if not limit or request.memory_mib > limit:
            raise HoldConflict("所需显存超过可用容量")
        with self.edit() as holds:
            if gpu.index in holds:
                raise HoldConflict("此卡已有占卡记录，请先刷新查看")
            hold = GpuHold(
                **request.model_dump(),
                status="armed" if request.after_run_id else "pending",
                created_at=now,
            )
            holds[gpu.index] = hold
            return hold

    def release(self, request: ReleaseRequest) -> GpuHold | None:
        with self.edit() as holds:
            entry = holds.get(request.gpu_index)
            if entry is None:
                return None
            if entry.id != request.hold_id or entry.server_id != request.server_id:
                raise HoldConflict("占卡记录已变化，请刷新后重试")
            if entry.expires_at is None or entry.status == "failed":
                del holds[request.gpu_index]
                return None
            entry.status = "releasing"
            return entry
