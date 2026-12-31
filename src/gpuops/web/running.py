"""Per-host, on-demand samples for the running experiments panel."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from gpuops.control import RemoteTarget
from gpuops.models import JobRecord, JobStatus, JobSummary
from gpuops.progress import STALE_SECONDS
from gpuops.watch import WatchRound, WatchTransport
from gpuops.web.log_eta import JOB_LOG_MAX_AGE_SECONDS, LogEtaCollector
from gpuops.web.progress import unknown
from gpuops.web.recent import RecentCompute

SAMPLE_SECONDS = 30
JsonObject = dict[str, Any]
Estimate = Callable[[JobSummary, RemoteTarget, datetime], JsonObject]
_PROGRESS_FIELDS = (
    "phase",
    "current",
    "total",
    "observed_at",
    "eta_seconds",
    "eta_status",
    "stale",
)
_COMPUTE_FIELDS = (
    "phase",
    "precision",
    "observed_at",
    "tflops_per_second",
    "mfu_percent",
    "peak_tflops",
    "gpu_count",
    "allows_sharing",
    "issue",
    "issue_detail",
)


def _report(data: JsonObject, fields: tuple[str, ...], now: datetime) -> JsonObject:
    row = {key: data[key] for key in fields if key in data}
    if row.get("observed_at"):
        age = now - datetime.fromisoformat(row["observed_at"])
        if age.total_seconds() > STALE_SECONDS:
            row["stale"] = True
            row["age_seconds"] = int(age.total_seconds())
    return row


def _clock_offset(worker: JsonObject, received: datetime) -> timedelta:
    # A ready heartbeat is on the emitter's clock, usually a few seconds
    # behind the reply. Ignore normal tick and transport delays.
    heartbeat = worker.get("heartbeat_at")
    if worker.get("ready") and heartbeat:
        delta = datetime.fromisoformat(heartbeat) - received
        if abs(delta.total_seconds()) > 20:
            return delta
    return timedelta(0)


@dataclass
class _Job:
    summary: JobSummary
    sampled: datetime | None = None
    clock_offset: timedelta = timedelta(0)
    status: str = "pending"
    health: str | None = None
    progress: JsonObject = field(default_factory=dict)
    compute: JsonObject = field(default_factory=dict)
    series: RecentCompute = field(default_factory=RecentCompute)

    def update(self, observation: JsonObject, now: datetime, offset: timedelta) -> None:
        # The watch reply also contains commands, environment, result paths and logs
        # of health changes. Keep only the measurements used by this view.
        metrics = observation.get("metrics", {})
        self.sampled = now
        self.clock_offset = offset
        self.health = observation.get("health", {}).get("status")
        self.progress = _report(metrics.get("progress", {}), _PROGRESS_FIELDS, now + offset)
        compute = metrics.get("compute", {})
        self.compute = _report(compute, _COMPUTE_FIELDS, now + offset)
        self.status = metrics.get("report_status", "ok" if self.compute else "none")
        self.series.add(compute)

    def phase_eta(self, now: datetime) -> JsonObject | None:
        if (
            not self.progress
            or not self.sampled
            or self.status == "error"
            or self.summary.status != JobStatus.RUNNING
            or (now - self.sampled).total_seconds() > JOB_LOG_MAX_AGE_SECONDS
        ):
            return None
        progress = _report(self.progress, _PROGRESS_FIELDS, now + self.clock_offset)
        evidence = {
            "format": "gpuops_progress",
            "progress": {k: progress[k] for k in ("current", "total", "phase")},
            "observed_at": progress["observed_at"],
        }
        if progress.get("stale"):
            return {**evidence, **unknown("阶段进度超过 10 分钟未更新")}
        seconds = progress.get("eta_seconds")
        if seconds is None:
            return {**evidence, **unknown("当前阶段暂无可靠估计")}
        end = self.sampled + timedelta(seconds=seconds)
        if end <= now:
            return {**evidence, **unknown("已超过本阶段预计完成时间")}
        return {
            **evidence,
            "end_at": end.isoformat(),
            "label": "阶段估计",
            "scope": "phase",
            "source_kind": "logs",
            "confidence": "low",
            "basis": progress["phase"],
            "reason": "仅估计当前阶段的剩余时间",
        }

    def row(
        self, now: datetime, target: RemoteTarget, estimate: Estimate, online: bool
    ) -> JsonObject:
        job = self.summary
        row: JsonObject = {
            "run_id": job.run_id,
            "name": job.name,
            "project": job.project,
            "status": job.status.value,
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "gpus": job.allocated_gpus,
            "gpu_uuids": job.gpu_uuids,
            "exclusive": job.exclusive,
        }
        if job.status != JobStatus.RUNNING:
            return row
        row["report_status"] = self.status
        if self.health:
            row["health"] = {"status": self.health}
        remote_now = now + self.clock_offset
        if self.progress:
            row["progress"] = _report(self.progress, _PROGRESS_FIELDS, remote_now)
            if row["progress"].get("stale"):
                row["progress"].pop("eta_seconds", None)
        if self.compute:
            row["compute"] = _report(self.compute, _COMPUTE_FIELDS, remote_now)
        if not online or self.status == "error":
            row["eta"] = unknown("暂时无法更新")
            for key in ("progress", "compute"):
                if key in row:
                    row[key]["stale"] = True
                    row[key].pop("eta_seconds", None)
            return row
        if "tflops_per_second" in self.compute:
            recent = self.series.view(remote_now, self.compute.get("peak_tflops"))
            if recent:
                row["recent"] = recent
        eta = estimate(job, target, now)
        row["eta"] = {
            k: eta[k]
            for k in (
                "end_at",
                "label",
                "scope",
                "confidence",
                "source_kind",
                "format",
                "basis",
                "reason",
                "observed_at",
            )
            if k in eta
        }
        return row


@dataclass
class RunningServer:
    """A single in-flight sample shared by all tabs, with no periodic background loop."""

    target: RemoteTarget
    jobs: dict[str, _Job] = field(default_factory=dict)
    roster: tuple[JobSummary, ...] | None = None
    online: bool | None = None
    last_roster: float = 0
    error_kind: str | None = None
    sampled_at: datetime | None = None
    next_sample: float = 0
    task: asyncio.Task[None] | None = None

    async def update(
        self,
        jobs: tuple[JobSummary, ...],
        transport: WatchTransport,
        clock: Callable[[], datetime],
        monotonic: Callable[[], float],
    ) -> None:
        self.online = True
        if self.roster is not jobs:
            self.roster = jobs
            current = {}
            for job in jobs:
                if job.status == JobStatus.QUEUED or job.status.terminal:
                    continue
                previous = self.jobs.get(job.run_id)
                if previous and previous.summary.started_at == job.started_at:
                    previous.summary = job
                    current[job.run_id] = previous
                else:
                    current[job.run_id] = _Job(job)
            self.jobs = current
        current = self.jobs
        ids = {key for key, row in current.items() if row.summary.status == JobStatus.RUNNING}
        if not ids:
            self.sampled_at = clock()
            return
        if monotonic() < self.next_sample:
            return
        self.next_sample = monotonic() + SAMPLE_SECONDS
        sample = WatchRound(include_metrics=True)
        await sample.collect(transport, {self.target: ids})
        now = clock()
        offset = _clock_offset(sample.workers.get(self.target, {}), now)
        if self.target not in sample.worker_errors:
            self.sampled_at = now
        for run_id in ids:
            key = self.target, run_id
            record = sample.jobs_observed.get(key)
            row = current.get(run_id)
            if row is None:  # Removed while this read was in flight.
                continue
            if not isinstance(record, JobRecord) or self.target in sample.worker_errors:
                row.status = "error"
                continue
            if record.status.terminal:
                del current[run_id]
            elif (
                record.status != JobStatus.RUNNING
                or not record.launch
                or record.launch.started_at != row.summary.started_at
            ):
                current[run_id] = _Job(JobSummary.from_record(record))
            else:
                row.update(sample.observations.get(key, {}), now, offset)

    def view(self, now: datetime, estimate: Estimate, logs: LogEtaCollector | None) -> JsonObject:
        if logs and self.online:
            for job in self.jobs.values():
                start = job.summary.started_at
                if start and job.series.needs_history:
                    content = logs.managed_content(self.target, job.summary.run_id)
                    if content:
                        job.series.seed(content, start)
        error = None
        if self.online is False:
            error = (
                "Worker 状态异常，作业未知" if self.error_kind == "worker" else "服务器暂时无法连接"
            )
        return {
            "id": self.target.server_id,
            "online": self.online is True,
            "loading": self.online is None,
            "sampled_at": self.sampled_at.isoformat() if self.sampled_at else None,
            "error": error,
            "error_kind": self.error_kind,
            "jobs": [
                job.row(now, self.target, estimate, bool(self.online)) for job in self.jobs.values()
            ]
            if self.online is not None
            else [],
        }
