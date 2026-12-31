"""Live remote queue and managed-job adapter for the local dashboard."""

from __future__ import annotations

import asyncio
import shlex
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

import gpuops.config as config
from gpuops.control import RemoteTarget
from gpuops.core.holds import HoldRequest, ReleaseRequest
from gpuops.models import (
    ACTIVE_JOB_STATUSES,
    JobRecord,
    JobStatus,
    JobSummary,
    experiment_fields,
    utc_now,
)
from gpuops.queries import collect_history
from gpuops.recap import RecapTransport, collect_recap
from gpuops.ssh import SSHError
from gpuops.transport import JobDetail, JobHistory, RemoteWorkerError, unknown_job_explanation
from gpuops.watch import WatchTransport
from gpuops.web.job_eta import job_estimate, managed_log_estimate
from gpuops.web.log_eta import JOB_LOG_MAX_AGE_SECONDS, LogEtaCollector
from gpuops.web.provider import (
    DashboardProvider,
    JsonObject,
    LiveProvider,
    ProviderConflict,
    ProviderUnavailable,
)
from gpuops.web.running import RunningServer


class QueueTransport(RecapTransport, WatchTransport, Protocol):
    async def list_summaries(
        self, target: RemoteTarget, *, statuses: set[JobStatus]
    ) -> list[JobSummary]: ...

    async def history(
        self, target: RemoteTarget, *, limit: int, project: str | None, cursor: str | None
    ) -> JobHistory: ...

    async def get_job(self, target: RemoteTarget, run_id: str) -> JobRecord | None: ...

    async def get_job_detail(self, target: RemoteTarget, run_id: str) -> JobDetail | None: ...

    async def get_logs(
        self,
        target: RemoteTarget,
        run_id: str,
        *,
        tail_bytes: int,
    ) -> JsonObject: ...

    async def cancel(self, target: RemoteTarget, run_id: str) -> JobRecord: ...

    async def gpu_hold(
        self, target: RemoteTarget, request: HoldRequest | ReleaseRequest
    ) -> JsonObject: ...


@dataclass(frozen=True)
class _HostJobs:
    target: RemoteTarget
    jobs: tuple[JobSummary, ...]
    received: float
    error: str | None = None
    error_kind: str | None = None

    @property
    def online(self) -> bool:
        return self.error is None


class ControlDashboardProvider:
    """Combine live monitoring with fault-isolated remote worker state."""

    def __init__(
        self,
        snapshot_provider: DashboardProvider,
        transport: QueueTransport,
        targets: Sequence[RemoteTarget] | None = None,
        *,
        clock: Callable[[], datetime] = utc_now,
        monotonic: Callable[[], float] = time.monotonic,
        queue_cache_seconds: float = 15.0,
        overview_logs: LogEtaCollector | None = None,
        log_tail_bytes: int = 64 * 1024,
        max_log_tail_bytes: int = 1024 * 1024,
    ) -> None:
        if targets is not None and not targets:
            raise ValueError("at least one remote target is required")
        if targets is not None and len({target.server_id for target in targets}) != len(targets):
            raise ValueError("remote target server ids must be unique")
        if not 1 <= log_tail_bytes <= max_log_tail_bytes:
            raise ValueError("log_tail_bytes must be within the configured bound")
        self.snapshot_provider = snapshot_provider
        self.transport = transport
        self._targets = tuple(sorted(targets)) if targets is not None else None
        self.clock = clock
        self.monotonic = monotonic
        self.queue_cache_seconds = queue_cache_seconds
        self.overview_logs = overview_logs
        self.log_tail_bytes = log_tail_bytes
        self._log_samples: dict[tuple[str, str], tuple[JobRecord, dict]] = {}
        # Each host shares its in-flight summary read between queue and overview.
        self._rosters: dict[RemoteTarget, asyncio.Task[_HostJobs]] = {}
        self._running: dict[RemoteTarget, RunningServer] = {}

    @property
    def targets(self) -> tuple[RemoteTarget, ...]:
        """Resolve the same fleet as monitoring for each remote operation."""
        if self._targets is not None:
            return self._targets
        return tuple(RemoteTarget(target.id, target.ssh_host) for target in config.select_targets())

    async def get_snapshot(self) -> JsonObject:
        return await self.snapshot_provider.get_snapshot()

    async def get_process_etas(self) -> JsonObject:
        data = await self.snapshot_provider.get_process_etas()
        if not self.overview_logs or not self._running:
            return data
        now = self.clock()
        panels = {target.server_id: panel for target, panel in self._running.items()}
        for server in data["servers"]:
            panel = panels.get(server["id"])
            if not panel or not panel.online:
                continue
            ids = self.overview_logs.managed_processes(panel.target)
            for process in server["processes"]:
                job = panel.jobs.get(ids.get((process["pid"], process["start_time_ticks"]), ""))
                if job and (eta := job.phase_eta(now)):
                    process["eta"] = job_estimate(job.summary, now, eta)
        return data

    async def health(self) -> JsonObject:
        return await self.snapshot_provider.health()

    async def get_queue(self, *, fresh: bool = False) -> JsonObject:
        rosters = self._roster_tasks(fresh=fresh)
        hosts = await asyncio.gather(*(asyncio.shield(task) for task in rosters.values()))
        now = self.clock()
        items: list[JsonObject] = []
        for host in hosts:
            if not host.online:
                continue
            active_ids = {record.run_id for record in host.jobs}
            for key in list(self._log_samples):
                if key[0] == host.target.server_id and key[1] not in active_ids:
                    self._log_samples.pop(key)
            items.extend(
                _queue_item(record, host.target.server_id, self._estimate(record, host.target, now))
                for record in host.jobs
            )
        items.sort(key=_queue_item_sort_key)
        return {
            "updated_at": _iso(now),
            "mode": "live-control",
            "items": items,
            "servers": [
                {
                    "id": host.target.server_id,
                    "online": host.online,
                    "job_count": len(host.jobs),
                    "error": host.error,
                }
                for host in hosts
            ],
        }

    async def get_recap(self, *, since: str, project: str | None) -> JsonObject:
        return await collect_recap(
            self.transport, self.targets, since=since, project=project, now=self.clock()
        )

    async def get_history(
        self, *, limit: int = 50, project: str | None = None, cursor: str | None = None
    ) -> JsonObject:
        page = await collect_history(
            self.transport, self.targets, limit=limit, project=project, cursor=cursor
        )
        return {
            "updated_at": _iso(self.clock()),
            "mode": "live-control",
            "items": [
                _queue_item(record, target.server_id, job_estimate(record, self.clock()))
                for target, record in page.items
            ],
            "projects": page.projects,
            "next_cursor": page.next_cursor,
            "servers": [
                {
                    "id": host.target.server_id,
                    "online": host.error is None,
                    "error": _error_text(host.error) if host.error is not None else None,
                }
                for host in page.hosts
            ],
        }

    async def get_job(self, job_id: str, *, server: str | None = None) -> JsonObject | None:
        record: JobRecord | None = None
        if server is None:
            located = await self._locate(job_id)
            if located is None:
                return None
            target, record = located
        else:
            # The queue already names the server, so read that Worker only.
            known = self._target(server)
            if known is None:
                return None
            target = known

        async def load_detail() -> tuple[JobDetail | None, str | None]:
            try:
                return await self.transport.get_job_detail(target, job_id), None
            except Exception as error:
                return None, _error_text(error)

        async def load_logs() -> tuple[dict, str | None]:
            try:
                response = await self.transport.get_logs(
                    target,
                    job_id,
                    tail_bytes=self.log_tail_bytes,
                )
                response["content"] = (
                    str(response.get("content") or "")
                    .encode("utf-8")[-self.log_tail_bytes :]
                    .decode("utf-8", errors="replace")
                )
                return response, None
            except Exception as error:
                return {}, _error_text(error)

        (detail_result, detail_error), (log_response, log_error) = await asyncio.gather(
            load_detail(), load_logs()
        )
        now = self.clock()
        if detail_result is not None:
            record = detail_result.record
            explanation = detail_result.explanation
        else:
            if record is None:
                if detail_error is None:
                    return None
                # Keep the logs: read the plain record when only the explanation failed.
                try:
                    record = await self.transport.get_job(target, job_id)
                except Exception as error:
                    raise ProviderUnavailable(
                        f"cannot read {job_id!r} on {target.server_id}: {_error_text(error)}"
                    ) from error
                if record is None:
                    return None
            explanation = unknown_job_explanation(record, observed_at=now)

        summary = JobSummary.from_record(record)
        key = (target.server_id, record.run_id)
        if record.status == JobStatus.RUNNING and not log_error:
            self._log_samples[key] = (record, log_response)
            # Only visited running jobs are retained; queue reads prune completed jobs.
            if len(self._log_samples) > 32:
                self._log_samples.pop(next(iter(self._log_samples)))
        else:
            self._log_samples.pop(key, None)
        return _job_detail(
            record,
            target.server_id,
            self._estimate(summary, target, now),
            logs=_bounded_log_lines(str(log_response.get("content") or ""), self.log_tail_bytes),
            log_error=log_error,
            explanation=explanation,
            detail_error=detail_error,
        )

    def _estimate(self, record: JobSummary, target: RemoteTarget, now: datetime) -> JsonObject:
        if record.status != JobStatus.RUNNING or not record.started_at:
            return job_estimate(record, now)
        panel = self._running.get(target)
        if panel and panel.online:
            job = panel.jobs.get(record.run_id)
            if (
                job
                and job.summary.started_at == record.started_at
                and (phase := job.phase_eta(now))
            ):
                return job_estimate(record, now, phase)
        cached = self._log_samples.get((target.server_id, record.run_id))
        detail_time = record.started_at.timestamp()
        if (
            cached
            and cached[0].launch
            and cached[0].launch.started_at == record.started_at
            and now.timestamp() - cached[1]["sampled_at"] <= JOB_LOG_MAX_AGE_SECONDS
        ):
            detail_time = cached[1]["sampled_at"]
        else:
            cached = None
        log_eta = None
        if self.overview_logs:
            log_eta = self.overview_logs.cached_job_estimate(
                target, record.run_id, now=now.timestamp(), newer_than=detail_time
            )
        if log_eta is None and cached:
            log_eta = managed_log_estimate(*cached, now)
        return job_estimate(record, now, log_eta)

    async def gpu_hold(self, request: HoldRequest | ReleaseRequest) -> JsonObject:
        target = self._target(request.server_id)
        if target is None:
            raise ProviderConflict("服务器已从列表中移除")
        try:
            return await self.transport.gpu_hold(target, request)
        except RemoteWorkerError as error:
            if error.code in {"hold_conflict", "invalid_params", "host_mismatch"}:
                raise ProviderConflict(str(error)) from error
            raise ProviderUnavailable(_error_text(error)) from error
        except (OSError, SSHError) as error:
            raise ProviderUnavailable(_error_text(error)) from error
        finally:
            if isinstance(self.snapshot_provider, LiveProvider):
                await self.snapshot_provider.invalidate()

    async def cancel_job(self, job_id: str, *, server: str | None = None) -> JsonObject | None:
        if server is None:
            located = await self._locate(job_id)
            if located is None:
                return None
            target = located[0]
        else:
            known = self._target(server)
            if known is None:
                return None
            target = known
        cancel = getattr(self.transport, "cancel", None)
        if cancel is None:
            raise ProviderUnavailable("remote transport does not support cancellation")
        try:
            cancelled = await cancel(target, job_id)
        except RemoteWorkerError as error:
            if error.code == "job_not_found":
                return None
            raise ProviderUnavailable(
                f"cannot cancel {job_id!r} on {target.server_id}: {_error_text(error)}"
            ) from error
        except Exception as error:
            raise ProviderUnavailable(
                f"cannot cancel {job_id!r} on {target.server_id}: {_error_text(error)}"
            ) from error
        if cancelled.run_id != job_id:
            raise ProviderConflict("remote cancellation returned a different run id")
        self._rosters.clear()
        panel = self._running.get(target)
        if panel:
            panel.jobs.pop(job_id, None)
            panel.roster = None
        return {
            "id": cancelled.run_id,
            "server": target.server_id,
            "state": _ui_state(cancelled.status),
            "raw_state": cancelled.status.value,
            "accepted": cancelled.status in {JobStatus.CANCEL_REQUESTED, JobStatus.CANCELLED},
        }

    def _target(self, server_id: str) -> RemoteTarget | None:
        return next((target for target in self.targets if target.server_id == server_id), None)

    def _roster_tasks(self, *, fresh: bool) -> dict[RemoteTarget, asyncio.Task[_HostJobs]]:
        tasks = {}
        for target in self.targets:
            task = self._rosters.get(target)
            if (
                fresh
                or task is None
                or task.cancelled()
                or (
                    task.done()
                    and (
                        not task.result().online
                        or self.monotonic() - task.result().received >= self.queue_cache_seconds
                    )
                )
            ):
                task = asyncio.create_task(self._collect_host(target))
            tasks[target] = task
        self._rosters = tasks
        return tasks

    async def _collect_host(self, target: RemoteTarget) -> _HostJobs:
        try:
            jobs = await self.transport.list_summaries(target, statuses=ACTIVE_JOB_STATUSES)
            return _HostJobs(target, tuple(jobs), self.monotonic())
        except Exception as error:
            worker = isinstance(error, RemoteWorkerError) and error.code != "transport_error"
            kind = "worker" if worker else "connection"
            return _HostJobs(target, (), self.monotonic(), _error_text(error), kind)

    async def get_running(self) -> JsonObject:
        rosters = self._roster_tasks(fresh=False)
        panels = {}
        tasks = []
        for target, roster in rosters.items():
            panel = self._running.get(target) or RunningServer(target)
            panels[target] = panel
            if panel.online and self.monotonic() - panel.last_roster > JOB_LOG_MAX_AGE_SECONDS:
                panel.online = None
            if panel.task is None or panel.task.done():
                panel.task = asyncio.create_task(self._sample_running(panel, roster))
            tasks.append(panel.task)
        self._running = panels
        if tasks:
            # Give the first paint a short head start. A slow SSH connection
            # continues independently and its rows appear on the next poll.
            cold = all(panel.online is None for panel in panels.values())
            await asyncio.wait(tasks, timeout=1.75 if cold else 0.01)
        now = self.clock()
        return {
            "updated_at": _iso(now),
            "servers": [
                panel.view(now, self._estimate, self.overview_logs) for panel in panels.values()
            ],
        }

    async def _sample_running(self, panel: RunningServer, roster: asyncio.Task[_HostJobs]) -> None:
        host = await asyncio.shield(roster)
        if self._rosters.get(panel.target) is not roster:
            # A manual refresh or cancellation superseded this read.
            return
        panel.error_kind = host.error_kind
        if not host.online:
            panel.online = False
            return
        panel.last_roster = host.received
        await panel.update(host.jobs, self.transport, self.clock, self.monotonic)

    async def _locate(self, job_id: str) -> tuple[RemoteTarget, JobRecord] | None:
        async def locate(target: RemoteTarget) -> tuple[RemoteTarget, JobRecord | None, str | None]:
            try:
                return target, await self.transport.get_job(target, job_id), None
            except Exception as error:
                return target, None, _error_text(error)

        hosts = await asyncio.gather(*(locate(target) for target in self.targets))
        matches = [(target, record) for target, record, _error in hosts if record is not None]
        if len(matches) > 1:
            servers = ", ".join(match[0].server_id for match in matches)
            raise ProviderConflict(f"job {job_id!r} exists on multiple servers: {servers}")
        if matches:
            return matches[0]
        failed = [target.server_id for target, _record, error in hosts if error is not None]
        if failed:
            raise ProviderUnavailable(
                f"cannot determine whether job {job_id!r} exists; unavailable: {', '.join(failed)}"
            )
        return None


def _queue_item(record: JobSummary, server_id: str, eta: JsonObject) -> JsonObject:
    return {
        "id": record.run_id,
        "name": record.name,
        "project": record.project,
        "state": _ui_state(record.status),
        "raw_state": record.status.value,
        "server": server_id,
        "gpus": record.gpus,
        "exclusive": record.exclusive,
        "memory_mib": record.memory_mib,
        "priority": record.priority.value,
        "submitted_at": _iso(record.created_at),
        "estimated_start": _iso(record.started_at),
        "estimated_end": eta.get("end_at"),
        "eta_confidence": eta["confidence"],
        "eta": eta,
        "finished_at": _iso(record.finished_at),
    }


def _job_detail(
    record: JobRecord,
    server_id: str,
    eta: JsonObject,
    *,
    logs: list[str],
    log_error: str | None,
    explanation: JsonObject,
    detail_error: str | None,
) -> JsonObject:
    detail = _queue_item(JobSummary.from_record(record), server_id, eta)
    detail.update(
        {
            **experiment_fields(record.spec),
            **record.cancellation_fields(),
            "command": shlex.join(record.spec.command),
            "working_directory": record.spec.working_directory,
            "created_by": record.spec.metadata.get("created_by") or "unknown",
            "progress": None,
            "logs": logs,
            "log_error": log_error,
            "console_incomplete": record.console_incomplete,
            "detail_error": detail_error,
            "explanation": explanation,
            "failure_reason": record.failure_reason,
            "events": _record_events(record),
        }
    )
    return detail


def _record_events(record: JobRecord) -> list[JsonObject]:
    events: list[JsonObject] = [
        {
            "at": _iso(record.created_at),
            "type": "submitted",
            "message": "作业已进入调度队列",
        }
    ]
    if record.launch is not None:
        events.append(
            {
                "at": _iso(record.launch.started_at),
                "type": "started",
                "message": "作业已启动",
            }
        )
    if record.finished_at is not None:
        events.append(
            {
                "at": _iso(record.finished_at),
                "type": record.status.value,
                "message": "作业已结束",
            }
        )
    return events


def _ui_state(status: JobStatus) -> str:
    if status in {JobStatus.QUEUED, JobStatus.LEASED}:
        return "queued"
    if status in {JobStatus.STARTING, JobStatus.RUNNING, JobStatus.CANCEL_REQUESTED}:
        return "running"
    if status == JobStatus.SUCCEEDED:
        return "finished"
    return status.value


def _queue_item_sort_key(item: JsonObject) -> tuple[int, int, str, str]:
    state_order = {
        "running": 0,
        "queued": 1,
        "failed": 2,
        "cancelled": 3,
        "finished": 4,
    }
    return (
        state_order.get(str(item["state"]), 5),
        {"urgent": 0, "high": 1, "normal": 2, "low": 3}.get(str(item["priority"]), 4),
        str(item["submitted_at"]),
        str(item["id"]),
    )


def _bounded_log_lines(content: str, limit: int) -> list[str]:
    encoded = content.encode("utf-8", errors="replace")
    bounded = encoded[-limit:]
    return bounded.decode("utf-8", errors="ignore").splitlines()


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat()


def _error_text(error: BaseException) -> str:
    message = str(error).strip() or error.__class__.__name__
    return f"{error.__class__.__name__}: {message}".replace("\n", " ")[:400]
