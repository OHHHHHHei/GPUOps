"""Worker-owned CUDA allocations for a short gap between experiments."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

from gpuops.core.capacity import ALLOCATED_STATUSES, records_on_gpu
from gpuops.core.holds import GpuHold, HoldStore
from gpuops.core.queue import JobNotFound, QueueStore
from gpuops.core.resources import (
    DEFAULT_RESOURCE_ELIGIBILITY_POLICY,
    GpuEligibility,
    GpuResource,
    GpuTelemetry,
    ServerResourceSnapshot,
)
from gpuops.models import JobRecord, JobStatus, utc_now
from gpuops.worker.process_identity import read_process_identity
from gpuops.worker.sampling import CachedGpuProbe
from gpuops.worker.supervisor_records import ProcessIdentity

# Never turn a failed acquisition into a standing request for the next idle card.
START_WINDOW = timedelta(seconds=30)


@dataclass
class Holder:
    process: subprocess.Popen[bytes]
    identity: ProcessIdentity | None
    uuid: str
    ready: bool = False

    @classmethod
    def start(cls, hold: GpuHold) -> Holder:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "gpuops.worker.hold_child",
                hold.gpu_uuid,
                str(hold.memory_mib),
                str(hold.minutes * 60),
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": hold.gpu_uuid},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return cls(process, read_process_identity(process.pid), hold.gpu_uuid)

    def observe(self) -> str | None:
        """Read the one-line startup result without waiting for the GPU driver."""
        pipe = self.process.stdout
        if not self.ready and pipe is not None and select.select([pipe], [], [], 0)[0]:
            response = pipe.readline().decode("utf-8", "replace").strip()
            if response != "ready":
                return response or "占卡进程启动失败"
            self.ready = True
        if self.process.poll() is not None:
            return "占卡进程已退出"
        return None

    def stop(self) -> bool:
        """Signal only our live Popen handle, never a PID from a file or a client."""
        if self.process.stdin is not None:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                return False
        if self.process.stdout is not None:
            self.process.stdout.close()
        return True

    def reclaimable(self, gpu: GpuResource) -> GpuResource:
        """Discount only this live holder in the scheduler's private sample."""
        identity = self.identity
        if (
            not self.ready
            or not identity
            or gpu.uuid != self.uuid
            or gpu.error
            or self.process.poll() is not None
            or not gpu.process_count
            or gpu.memory_used_mib is None
        ):
            return gpu
        group = next(
            (
                g
                for g in gpu.group_memory
                if (g.pgid, g.leader_start_ticks, g.boot_id)
                == (identity.pid, identity.start_ticks, identity.boot_id)
            ),
            None,
        )
        if group is None or group.memory_mib > gpu.memory_used_mib:
            return gpu
        used = gpu.memory_used_mib - group.memory_mib
        others = gpu.process_count - 1
        telemetry = GpuTelemetry(others, gpu.utilization_percent, used)
        return gpu.model_copy(
            update={
                "memory_used_mib": used,
                "process_count": others,
                "group_memory": [g for g in gpu.group_memory if g != group],
                "idle": DEFAULT_RESOURCE_ELIGIBILITY_POLICY.classify(telemetry)
                == GpuEligibility.IDLE,
            }
        )


class HoldManager:
    """Run only from the Worker loop, after ordinary scheduling has had first choice."""

    def __init__(
        self, queue: QueueStore, probe: CachedGpuProbe, *, clock: Callable[[], datetime] = utc_now
    ):
        self.queue = queue
        self.store = HoldStore(queue.root.parent)
        self.probe = probe
        self.clock = clock
        self.children: dict[int, Holder] = {}

    def confirmation_samples(self) -> tuple[ServerResourceSnapshot, ServerResourceSnapshot] | None:
        pair = self.probe.confirmation_samples()
        if pair is None or not self.children:
            return pair
        return self._for_scheduler(pair[0]), self._for_scheduler(pair[1])

    def _for_scheduler(self, sample: ServerResourceSnapshot) -> ServerResourceSnapshot:
        return sample.model_copy(
            update={
                "gpus": [
                    self.children[g.index].reclaimable(g) if g.index in self.children else g
                    for g in sample.gpus
                ]
            }
        )

    def handoff(self, indices: Iterable[int]) -> bool:
        """Wait for the allocation to be returned before launching a leased job."""
        for index in indices:
            holder = self.children.get(index)
            if holder is not None:
                if not holder.stop():
                    return False
                del self.children[index]
        return True

    def advance(self, leased: set[int]) -> None:
        if not self.store.path.exists() and not self.children:
            return
        now = self.clock()
        starts: list[GpuHold] = []
        with self.store.edit() as holds:
            for index in self.children.keys() - holds.keys():
                self.handoff([index])
            pending = [
                h
                for h in holds.values()
                if h.status in {"armed", "pending"} and h.expires_at is None
            ]
            cards = self.probe.snapshot().by_index() if pending else {}
            active = self.queue.list(set(ALLOCATED_STATUSES)) if pending else []
            for index, hold in list(holds.items()):
                if hold.status == "failed":
                    continue
                if hold.status == "armed" and any(
                    job.run_id == hold.after_run_id and job.status == JobStatus.RUNNING
                    for job in active
                ):
                    # A second shared job may lease the card while the original is still running.
                    continue
                child = self.children.get(index)
                if (
                    index in leased
                    or hold.status == "releasing"
                    or (hold.expires_at and now >= hold.expires_at)
                    or (child and child.process.poll() == -signal.SIGALRM)
                ):
                    if self.handoff([index]):
                        del holds[index]
                    continue
                if child:
                    error = child.observe()
                    if (
                        not child.ready
                        and hold.expires_at
                        and now
                        >= (hold.expires_at - timedelta(minutes=hold.minutes) + START_WINDOW)
                    ):
                        error = "占卡进程启动超时"
                    if error:
                        if self.handoff([index]):
                            hold.status, hold.message = "failed", error
                            hold.expires_at = None
                    elif child.ready:
                        hold.status = "holding"
                elif hold.expires_at:
                    # The Worker that owned the pipe is gone. Never re-arm its allocation.
                    hold.status, hold.message = "failed", "占卡进程已结束"
                    hold.expires_at = None
                elif self._can_start(hold, cards.get(index), active, now):
                    hold.expires_at = now + timedelta(minutes=hold.minutes)
                    starts.append(hold)

        # Publish the original deadline before touching CUDA, even across Worker restarts.
        for hold in starts:
            try:
                self.children[hold.gpu_index] = Holder.start(hold)
            except OSError:
                with self.store.edit() as rows:
                    row = rows.get(hold.gpu_index)
                    if row and row.id == hold.id:
                        row.status, row.message = "failed", "无法启动占卡进程"
                        row.expires_at = None

    def _can_start(
        self, hold: GpuHold, gpu: GpuResource | None, active: list[JobRecord], now: datetime
    ) -> bool:
        since = hold.created_at
        if hold.after_run_id:
            try:
                record = self.queue.get(hold.after_run_id)
            except JobNotFound:
                hold.status, hold.message = "failed", "原作业记录不存在"
                return False
            if (
                record.status not in {JobStatus.SUCCEEDED, JobStatus.FAILED}
                or not record.finished_at
            ):
                hold.status, hold.message = "failed", "原作业已取消或状态已变更"
                return False
            since = record.finished_at
            hold.status = "pending"
        if now - since > START_WINDOW:
            hold.status, hold.message = "failed", "未及时确认显卡空闲，请刷新后重试"
        elif hold.server_id != self.probe.server_id or (gpu and gpu.uuid != hold.gpu_uuid):
            hold.status, hold.message = "failed", "显卡身份已变更"
        elif (
            gpu is None
            or gpu.error
            or not gpu.sampled_at
            or hold.after_run_id
            and gpu.sampled_at < since
        ):
            return False
        elif any(records_on_gpu(gpu.index, gpu.uuid, active, server_id=hold.server_id, now=None)):
            hold.status, hold.message = "failed", "已有 GPUOps 作业接手此卡"
        elif not gpu.can_allocate(hold.memory_mib):
            hold.status, hold.message = "failed", "显卡已被占用或剩余显存不足"
        else:
            return True
        return False
