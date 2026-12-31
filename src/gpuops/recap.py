"""Read-only project handoff and windowed resource accounting."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone
from math import ceil, fsum
from pathlib import Path
from typing import Any, Protocol

from gpuops.batches import scan_batches
from gpuops.cli_errors import error_payload
from gpuops.control import RemoteTarget
from gpuops.followups import FollowupStore
from gpuops.history import RecapItem, RecapPage
from gpuops.models import WORKLOADS, JobStatus, parse_duration, utc_now
from gpuops.watch import flag_reused_results

Row = dict[str, Any]
ALL_HISTORY = datetime.min.replace(tzinfo=timezone.utc)


class RecapTransport(Protocol):
    async def recap_page(
        self,
        target: RemoteTarget,
        *,
        since: datetime,
        project: str | None,
        cursor: str | None,
        summary: bool = False,
    ) -> RecapPage: ...


async def _recent(
    transport: RecapTransport,
    target: RemoteTarget,
    since: datetime,
    project: str | None,
    now: datetime,
    summary: bool,
) -> tuple[list[Row], list[Row]]:
    # Keep earlier pages if a host disconnects. A job may finish during paging.
    jobs: dict[str, Row] = {}
    errors: list[Row] = []
    cursor = None
    try:
        while True:
            page = await transport.recap_page(
                target, since=since, project=project, cursor=cursor, summary=summary
            )
            errors.extend(dict(e, server_id=target.server_id) for e in page.errors)
            for item in page.jobs:
                jobs[item.summary.run_id] = _job_row(target, item, since, now)
            if not page.next_cursor:
                break
            cursor = page.next_cursor
    except Exception as error:
        detail = error_payload(error)
        errors.append(
            {
                "server_id": target.server_id,
                "scope": "recap",
                "error": detail["error"],
                "error_code": detail["error_code"],
            }
        )
    return list(jobs.values()), errors


def _job_row(target: RemoteTarget, item: RecapItem, since: datetime, now: datetime) -> Row:
    summary = item.summary
    row: Row = {
        "server_id": target.server_id,
        "run_id": summary.run_id,
        **item.details,
        "exit_code": item.exit_code,
        "console_incomplete": item.console_incomplete,
    }
    if item.observation is not None:
        row["observation"] = item.observation
    if item.observation_error:
        row["observation_error"] = item.observation_error
    # Lifetime cause totals cannot be divided at an arbitrary window boundary.
    if item.queue_wait and summary.created_at >= since:
        row["queue_wait"] = item.queue_wait
    started = summary.started_at
    end = min(summary.finished_at or now, now)
    if exited := item.details.get("supervisor_exited_at"):
        end = min(end, datetime.fromisoformat(exited))
    seconds = max(0.0, (end - max(started, since)).total_seconds()) if started else 0.0
    wait = max(0.0, (min(started or end, now) - max(summary.created_at, since)).total_seconds())
    row.update(
        name=summary.name,
        project=summary.project,
        status=summary.status.value,
        started_at=started.isoformat() if started else None,
        finished_at=summary.finished_at.isoformat() if summary.finished_at else None,
        created_at=summary.created_at.isoformat(),
        allows_sharing=not summary.exclusive,
        _cards=[summary.gpu_uuids.get(index, str(index)) for index in summary.allocated_gpus],
        _span=(max(started, since), end) if started and seconds else None,
        allocated_gpus=summary.allocated_gpus,
        gpu_seconds=seconds * len(summary.allocated_gpus),
        wait_seconds=wait,
    )
    # The Worker can observe an exit after the controller started its query.
    # Use that terminal snapshot, even if the two clocks disagree.
    if started and summary.finished_at and since <= summary.finished_at:
        row["compute"] = (
            item.compute.model_dump(exclude_none=True) if item.compute else {"status": "not_saved"}
        )
        if started < since:
            row["compute"]["started_before_window"] = True
    issues = []
    if summary.status == JobStatus.FAILED:
        issues.append("failed")
    if row.get("console_incomplete"):
        issues.append("console_incomplete")
    if row.get("observation_error"):
        issues.append("unobserved")
    observation = row.get("observation", {})
    if (health := observation.get("health", {}).get("status")) in {
        "possibly_stalled",
        "possibly_not_exiting",
        "waiting_for_space",
    }:
        issues.append(health)
    if (result := observation.get("result", {}).get("status")) in {
        "stale",
        "changed_after_finish",
        "missing",
        "unavailable",
    }:
        issues.append(f"result_{result}")
    row["issues"] = issues
    return row


def _card_hours(rows: list[Row], window: tuple[datetime, datetime] | None = None) -> float:
    """Union job intervals per device so simultaneous shared runs only count once."""
    spans: dict[tuple[str, str], list[tuple[datetime, datetime]]] = defaultdict(list)
    for row in rows:
        if not row["_span"]:
            continue
        start, end = row["_span"]
        if window:
            start, end = max(start, window[0]), min(end, window[1])
            if start >= end:
                continue
        for card in row["_cards"]:
            spans[row["server_id"], card].append((start, end))
    seconds = 0.0
    for intervals in spans.values():
        until = None
        for start, end in sorted(intervals):
            if until is None or end > until:
                seconds += (end - (max(start, until) if until else start)).total_seconds()
                until = end
    return round(seconds / 3600, 4)


def _trend(rows: list[Row], start: datetime, now: datetime) -> list[Row]:
    """UTC clock hours or calendar days, clipping both edge buckets to the request."""
    if not rows:
        return []
    start, now = start.astimezone(timezone.utc), now.astimezone(timezone.utc)
    edge = start.replace(minute=0, second=0, microsecond=0)
    step = timedelta(hours=1)
    if now - start > timedelta(hours=48):
        edge = edge.replace(hour=0)
        step = timedelta(days=ceil((now - start) / timedelta(days=90)))
    # A short job in a long window only contributes to the buckets it touches.
    buckets: list[list[Row]] = [[] for _ in range(ceil((now - edge) / step))]
    for row in rows:
        if span := row["_span"]:
            first = max(0, (span[0] - edge) // step)
            stop = min(len(buckets), ceil((span[1] - edge) / step))
            for index in range(first, stop):
                buckets[index].append(row)

    points = []
    for members in buckets:
        left, right = max(edge, start), min(edge + step, now)
        training = [row for row in members if row.get("workload") == "training"]
        points.append(
            {
                "from": left.isoformat(),
                "to": right.isoformat(),
                "card_hours": _card_hours(members, (left, right)),
                "training_card_hours": _card_hours(training, (left, right)),
            }
        )
        edge += step
    return points


def _top_failures(rows: list[Row]) -> list[Row]:
    costly = sorted(
        (row for row in rows if row["status"] == "failed" and row["gpu_seconds"] > 0),
        key=lambda row: (-row["gpu_seconds"], row["server_id"], row["run_id"]),
    )
    return [
        {
            **{k: row[k] for k in ("project", "server_id", "run_id")},
            "job_gpu_hours": round(row["gpu_seconds"] / 3600, 4),
        }
        for row in costly[:3]
    ]


def _sum_flops(values: Iterable[float]) -> float | None:
    try:
        return fsum(values)
    except OverflowError:
        return None


def _compute_account(rows: list[Row]) -> Row:
    counts = dict.fromkeys(("reported", "incomplete", "none", "not_saved", "implausible"), 0)
    by_workload: dict[str, list[float]] = defaultdict(list)
    by_status: dict[str, list[float]] = defaultdict(list)
    covered = total = 0.0
    earlier = running = 0
    for row in rows:
        if not row.get("started_at"):
            continue
        if not row.get("finished_at"):
            running += 1
            continue
        report = row.get("compute")
        if not report:
            continue
        counts[report["status"]] += 1
        duration = datetime.fromisoformat(row["finished_at"]) - datetime.fromisoformat(
            row["started_at"]
        )
        # Coverage weights the whole job, even when it started before the window.
        cost = max(0.0, duration.total_seconds()) * len(row["_cards"])
        total += cost
        if report.get("started_before_window"):
            earlier += 1
        if report["status"] in ("reported", "incomplete"):
            covered += cost
            workload = row.get("workload")
            by_workload[workload if workload in WORKLOADS else "unlabeled"].append(report["flops"])
            by_status[row["status"]].append(report["flops"])
    return {
        "flops": _sum_flops(v for group in by_status.values() for v in group)
        if by_status
        else None,
        "coverage_percent": round(100 * covered / total, 2) if total else None,
        "jobs": counts,
        "started_before_window": earlier,
        "running_excluded": running,
        "by_workload": {key: _sum_flops(group) for key, group in by_workload.items()},
        "by_status": {key: _sum_flops(group) for key, group in by_status.items()},
    }


def _account(rows: list[Row]) -> Row:
    by_status: Counter[str] = Counter()
    by_server: Counter[str] = Counter()
    blockers: Counter[str] = Counter()
    by_workload: dict[str, list[Row]] = defaultdict(list)
    observed = 0
    measured_wait = 0.0
    for row in rows:
        workload = row.get("workload")
        by_workload[workload if workload in WORKLOADS else "unlabeled"].append(row)
        by_status[row["status"]] += row["gpu_seconds"]
        by_server[row["server_id"]] += row["gpu_seconds"]
        if wait := row.get("queue_wait"):
            blockers.update(wait["blocker_seconds"])
            observed += 1
            measured_wait += wait["wait_seconds"]
    seconds = sum(by_status.values())
    labeled = sum(row["gpu_seconds"] for row in rows if row.get("workload") in WORKLOADS)
    result: Row = {
        "count": len(rows),
        "compute": _compute_account(rows),
        "by_workload": {
            key: {
                "count": len(group),
                "card_hours": _card_hours(group),
                "job_gpu_hours": round(sum(row["gpu_seconds"] for row in group) / 3600, 4),
            }
            for key, group in sorted(by_workload.items())
        },
        "labeled_percent": round(100 * labeled / seconds, 2) if seconds else None,
        "counts": dict(Counter(row["status"] for row in rows)),
        "issues": sum(bool(row["issues"]) for row in rows),
        "card_hours": _card_hours(rows),
        "job_gpu_hours": round(seconds / 3600, 4),
        "sharing_allowed_gpu_hours": round(
            sum(row["gpu_seconds"] for row in rows if row["allows_sharing"]) / 3600, 4
        ),
        "gpu_hours_by_status": {name: round(value / 3600, 4) for name, value in by_status.items()},
        "gpu_hours_by_server": {name: round(value / 3600, 4) for name, value in by_server.items()},
        "wait_hours": round(sum(row["wait_seconds"] for row in rows) / 3600, 4),
    }
    if observed:
        result["queue_wait"] = {
            "jobs": observed,
            "wait_seconds": round(measured_wait, 3),
            "blocker_seconds": {k: round(v, 3) for k, v in blockers.most_common()},
        }
    return result


def _notes(
    rows: list[Row], root: Path, *, include_open: bool = True
) -> tuple[dict[str, list[Row]], int]:
    """Keep a group conclusion once per project. A per-job event belongs to its own job only."""
    notes: dict[str, list[Row]] = defaultdict(list)
    index = {(row["server_id"], row["run_id"]): row["project"] for row in rows}
    invalid_count = 0
    records = root / "followups/records"
    if records.is_dir():
        events, invalid = FollowupStore(records).scan()
        invalid_count = len(invalid)
        for event in events:
            if event.status != "completed" or not event.summary:
                continue
            keys = {(event.server_id, event.run_id)}
            if event.mode == "all_terminal":
                keys.update(
                    (item["server_id"], item["run_id"])
                    for item in event.outcomes
                    if isinstance(item.get("server_id"), str)
                    and isinstance(item.get("run_id"), str)
                )
            projects = {index[key] for key in keys if key in index}
            if include_open and event.needs_user and event.job:
                projects.add(event.job.spec.project)
            for project in projects:
                notes[project].append(
                    {
                        "source": "followup",
                        "id": event.id,
                        "summary": event.summary,
                        "needs_user": event.needs_user,
                        "at": (event.completed_at or event.created_at).isoformat(),
                    }
                )
    batches, unreadable = scan_batches(root / "control-journal/batches")
    invalid_count += len(unreadable)
    visible = {(row.get("batch_id"), row["run_id"]) for row in rows}
    for batch in batches:
        if not batch.note:
            continue
        projects = {
            item.spec.project
            for item in batch.items
            if item.spec
            and ((include_open and batch.needs_user) or (batch.batch_id, item.run_id) in visible)
        }
        for project in projects:
            notes[project].append(
                {
                    "source": "batch",
                    "id": batch.batch_id,
                    "summary": batch.note,
                    "needs_user": batch.needs_user,
                    "at": (batch.note_at or batch.updated_at).isoformat(),
                }
            )
    return notes, invalid_count


def window_start(now: datetime, since: str) -> datetime:
    if since == "all":
        return ALL_HISTORY
    try:
        return now - parse_duration(since)
    except OverflowError as error:
        raise ValueError("recap window is too large") from error


async def collect_recap(
    transport: RecapTransport,
    targets: Sequence[RemoteTarget],
    *,
    since: str = "24h",
    project: str | None = None,
    now: datetime | None = None,
    state_root: Path | None = None,
    include_open: bool = True,
    include_charts: bool = True,
    summary: bool = False,
) -> Row:
    now = now or utc_now()
    start = window_start(now, since)
    if project == "":
        raise ValueError("project cannot be empty")
    rows: list[Row] = []
    errors: list[Row] = []
    for recent, failures in await asyncio.gather(
        *(_recent(transport, target, start, project, now, summary) for target in targets)
    ):
        rows.extend(recent)
        errors.extend(failures)
    if not summary:
        flag_reused_results(rows)
        for row in rows:
            if row.get("result_path_reused"):
                row["issues"].append("result_path_reused")
    notes, invalid = _notes(
        rows, state_root or Path.home() / ".local/state/gpuops", include_open=include_open
    )
    if project:
        notes = {name: values for name, values in notes.items() if name == project}
    return project_view(
        rows, start, now, errors, notes, invalid, include_charts=include_charts and not summary
    )


def project_view(
    rows: list[Row],
    start: datetime,
    now: datetime,
    errors: list[Row],
    notes: dict[str, list[Row]],
    invalid: int,
    *,
    include_charts: bool = True,
) -> Row:
    if start == ALL_HISTORY:
        # An empty period before the first recorded job should not flatten the chart.
        start = min((datetime.fromisoformat(row["created_at"]) for row in rows), default=now)

    def charts(group: list[Row]) -> Row:
        if not include_charts:
            return {}
        return {"trend": _trend(group, start, now), "top_failures": _top_failures(group)}

    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row["project"]].append(row)
    for name in notes:
        grouped.setdefault(name, [])
    projects = []
    for name, members in grouped.items():
        members.sort(
            key=lambda row: (
                bool(row["issues"]),
                row["finished_at"] or row["created_at"],
                row["run_id"],
            ),
            reverse=True,
        )
        findings = sorted(
            notes.get(name, []), key=lambda note: (note["needs_user"], note["at"]), reverse=True
        )
        projects.append(
            {
                "project": name,
                **_account(members),
                **charts(members),
                "jobs": members,
                "notes": findings,
                "needs_user": sum(note["needs_user"] for note in findings),
            }
        )
    projects.sort(key=lambda item: (-item["needs_user"], -item["issues"], item["project"]))
    totals = _account(rows)
    breakdown = charts(rows)
    for row in rows:
        row.pop("_span")
        row.pop("_cards")
    return {
        "from": start.isoformat(),
        "to": now.isoformat(),
        "partial": bool(errors or invalid),
        "errors": errors,
        "invalid_local_records": invalid,
        "totals": totals,
        **breakdown,
        "projects": projects,
    }
