"""Batch job observations shared by the CLI and the macOS checker."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, Literal, Protocol

from gpuops.cli_errors import CommandError, error_payload
from gpuops.config import select_client_targets
from gpuops.contracts import RunId
from gpuops.control import RemoteTarget, saved_submission
from gpuops.models import JobRecord, JobStatus, StrictModel, experiment_fields
from gpuops.ssh import SSHTimeoutError
from gpuops.worker.rpc import MAX_WATCH_JOBS

JobKey = tuple[RemoteTarget, str]
JobObservations = dict[JobKey, JobRecord | str]
WAIT_INTERVAL_SECONDS = 30
WATCH_TIMEOUT_SECONDS = 10


class JobReference(StrictModel):
    run_id: RunId
    server_id: str | None = None


def resolve_jobs(references: Iterable[JobReference]) -> list[JobKey]:
    """Pin each job to its saved destination or an explicitly named server."""
    jobs: list[JobKey] = []
    for ref in references:
        entry = saved_submission(ref.run_id)
        if entry is not None:
            if ref.server_id and ref.server_id != entry.server_id:
                raise ValueError("server_id conflicts with the saved submission destination")
            jobs.append((entry.target, ref.run_id))
        elif ref.server_id:
            target = select_client_targets([ref.server_id])[0]
            jobs.append(job_key(target.id, target.ssh_host, ref.run_id))
        else:
            raise ValueError(f"job {ref.run_id!r} has no local journal entry; provide server_id")
    return jobs


def job_key(server_id: str, ssh_host: str, run_id: str) -> JobKey:
    return RemoteTarget(server_id, ssh_host), run_id


def job_outcome(server_id: str, run_id: str, job: JobRecord | None) -> dict[str, Any]:
    return {
        "server_id": server_id,
        "run_id": run_id,
        "status": job.status.value if job is not None else None,
        "exit_code": job.exit_code if job is not None else None,
        "console_incomplete": job.console_incomplete if job is not None else None,
        "failure_reason": job.failure_reason if job is not None else None,
        "remote_workspace": job.spec.working_directory if job is not None else None,
        **(job.cancellation_fields() if job else {}),
        **(experiment_fields(job.spec) if job else {}),
    }


class WatchTransport(Protocol):
    async def watch(
        self, target: RemoteTarget, run_ids: list[str], *, metrics: bool = False
    ) -> dict[str, Any]: ...


@dataclass
class WatchRound:
    started: float = field(default_factory=monotonic)
    include_metrics: bool = False
    targets: int = 0
    jobs: int = 0
    ssh_calls: int = 0
    errors: list[dict[str, Any]] = field(default_factory=list)
    jobs_observed: JobObservations = field(default_factory=dict)
    observations: dict[JobKey, dict[str, Any]] = field(default_factory=dict)
    workers: dict[RemoteTarget, dict[str, Any]] = field(default_factory=dict)
    worker_errors: dict[RemoteTarget, str] = field(default_factory=dict)

    def error(
        self,
        scope: str,
        error: Exception,
        *,
        target: RemoteTarget | None = None,
        run_id: str | None = None,
        followup_id: str | None = None,
    ) -> None:
        row = {"scope": scope, **error_payload(error)}
        row.pop("ok", None)
        if target is not None:
            row.update(server_id=target.server_id, ssh_host=target.ssh_host)
        if run_id is not None:
            row["run_id"] = run_id
        if followup_id is not None:
            row["followup_id"] = followup_id
        self.errors.append(row)

    async def collect(
        self, transport: WatchTransport, requests: dict[RemoteTarget, set[str]]
    ) -> None:
        self.targets = len(requests)
        self.jobs = sum(len(ids) for ids in requests.values())
        await asyncio.gather(
            *(
                self._watch_target(transport, target, sorted(ids))
                for target, ids in requests.items()
            )
        )

    async def _watch_target(
        self, transport: WatchTransport, target: RemoteTarget, run_ids: list[str]
    ) -> None:
        # Empty batches still read Worker status for alerts.
        for offset in range(0, len(run_ids) or 1, MAX_WATCH_JOBS):
            batch = run_ids[offset : offset + MAX_WATCH_JOBS]
            self.ssh_calls += 1
            try:
                payload = (
                    await transport.watch(target, batch, metrics=True)
                    if self.include_metrics
                    else await transport.watch(target, batch)
                )
                jobs = payload["jobs"]
                worker = payload["worker"]
                self.workers.setdefault(target, worker)
            except Exception as error:
                self.error(
                    "watch",
                    CommandError("transport_error", str(error))
                    if isinstance(error, (SSHTimeoutError, ConnectionError, TimeoutError))
                    else error,
                    target=target,
                )
                self.worker_errors[target] = str(error)
                self.jobs_observed.update(((target, run_id), str(error)) for run_id in batch)
                continue
            if worker.get("error_code") == "version_mismatch":
                mismatch = CommandError("version_mismatch", worker["reason"])
                self.error("worker", mismatch, target=target)
                self.worker_errors[target] = str(mismatch)
            for run_id in batch:
                try:
                    value = jobs[run_id]
                    if value is None:
                        raise CommandError("job_not_found", f"job {run_id!r} was not found")
                    if isinstance(value, dict) and "error" in value:
                        detail = value["error"]
                        raise CommandError(detail["code"], detail["message"])
                    job = JobRecord.model_validate(value)
                    if job.run_id != run_id:
                        raise ValueError("observed job does not match the requested run_id")
                    self.jobs_observed[target, run_id] = job
                    observation = payload.get("observations", {}).get(run_id)
                    if isinstance(observation, dict):
                        self.observations[target, run_id] = observation
                except (KeyError, TypeError, ValueError) as error:
                    self.error("job", error, target=target, run_id=run_id)
                    self.jobs_observed[target, run_id] = str(error)


def flag_reused_results(rows: list[dict[str, Any]]) -> None:
    """A single file cannot independently establish outcomes for multiple runs."""
    first: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        result = row.get("observation", {}).get("result", {})
        path = result.get("path")
        if not path or result.get("status") == "not_run":
            continue
        other = first.setdefault((row["server_id"], path), row)
        if other["run_id"] != row["run_id"]:
            other["result_path_reused"] = row["result_path_reused"] = True


async def _recheck_results(
    transport: WatchTransport,
    earlier: set[JobKey],
    observations: dict[JobKey, dict[str, Any]],
    deadline: float | None,
) -> None:
    """Recheck earlier finishers once, using only the time left in the original wait."""
    requests: dict[RemoteTarget, set[str]] = {}
    for target, run_id in earlier:
        requests.setdefault(target, set()).add(run_id)
    check = WatchRound()
    budget = None if deadline is None else max(0.0, deadline - monotonic())
    # Job completion is already known. Keep any replies that arrived in time.
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(check.collect(transport, requests), timeout=budget)
    for key in earlier:
        result = check.observations.get(key, {}).get("result")
        if result:
            observations[key]["result"] = result
        else:
            old = observations[key]["result"]
            observations[key]["result"] = {
                "path": old.get("path"),
                "status": "unavailable",
                "message": "Final result check failed. Recheck this job before analysis.",
                "previous_status": old.get("status"),
                "modified_at": None,
                "size_bytes": None,
            }


async def wait_for_jobs(
    transport: WatchTransport,
    jobs: list[JobKey],
    *,
    timeout: float | None,
    until: Literal["complete", "failure", "snapshot", "change"],
) -> dict[str, Any]:
    """Use the same batched read for snapshots, transitions and terminal outcomes."""
    watching = until in ("snapshot", "change")
    latest: dict[JobKey, JobRecord] = {}
    unavailable: dict[JobKey, str] = {}
    observations: dict[JobKey, dict[str, Any]] = {}
    changed: dict[JobKey, str] = {}
    remaining = dict.fromkeys(jobs)
    deadline = monotonic() + timeout if timeout is not None else None
    earlier: set[JobKey] = set()

    async def poll() -> None:
        while remaining:
            requests: dict[RemoteTarget, set[str]] = {}
            for target, run_id in remaining:
                requests.setdefault(target, set()).add(run_id)
            check = WatchRound()
            try:
                await check.collect(transport, requests)
            except asyncio.CancelledError:
                # Never present a previous sample as fresh when a slower host missed the deadline.
                for key in remaining.keys() - check.jobs_observed.keys():
                    unavailable.setdefault(key, "query interrupted before a reply")
                raise
            finally:
                # A timeout on one host must keep results already returned by another.
                for key, observation in check.jobs_observed.items():
                    if isinstance(observation, str):
                        unavailable[key] = observation
                        continue
                    unavailable.pop(key, None)
                    if (
                        until == "change"
                        and key in latest
                        and latest[key].status != observation.status
                    ):
                        changed[key] = latest[key].status.value
                    latest[key] = observation
                    observations[key] = check.observations.get(key, {})
                    if observation.status.terminal:
                        del remaining[key]
            for error in check.errors:
                # Worker health is independent of job records returned by a
                # compatible RPC endpoint, including during Worker upgrades.
                if error["scope"] == "worker":
                    continue
                # Preserve the baseline across outages. A snapshot or a change
                # on another host is already due, so report a partial read now.
                if (
                    until != "snapshot"
                    and not changed
                    and error["scope"] == "watch"
                    and error["error_code"] == "transport_error"
                ):
                    continue
                raise CommandError(error["error_code"], error["error"])
            # An already finished sibling belongs to the baseline on each invocation.
            if until == "snapshot" or changed:
                return
            if until == "failure" and any(
                job.status in {JobStatus.FAILED, JobStatus.CANCELLED} for job in latest.values()
            ):
                return
            if remaining:
                earlier.update(
                    key
                    for key, details in check.observations.items()
                    if key not in remaining and details.get("result")
                )
                await asyncio.sleep(WAIT_INTERVAL_SECONDS)

    result: dict[str, Any] = {"ok": True}
    try:
        await asyncio.wait_for(poll(), timeout=timeout)
    except asyncio.TimeoutError:  # noqa: UP041
        result = error_payload(CommandError("wait_timeout", "timed out waiting for jobs"))
    except CommandError as error:
        result = error_payload(error)
    else:
        if earlier and not remaining:
            await _recheck_results(transport, earlier, observations, deadline)
        if not watching and any(job.status != JobStatus.SUCCEEDED for job in latest.values()):
            result = error_payload(
                CommandError("job_unsuccessful", "a job failed or was cancelled")
            )

    rows = []
    for key in jobs:
        target, run_id = key
        job = latest.get(key)
        row = job_outcome(target.server_id, run_id, job)
        if key in changed:
            row["previous_status"] = changed[key]
        if watching and job and job.allocation:
            row["allocated_gpus"] = job.allocation.gpu_indices
        if key in unavailable:
            row["observation_error"] = unavailable[key]
        elif observations.get(key):
            row["observation"] = observations[key]
        rows.append(row)
    flag_reused_results(rows)
    return {
        **result,
        "all_terminal": not remaining,
        **({} if watching else {"pending_run_ids": [run_id for _, run_id in remaining]}),
        "jobs": rows,
    }
