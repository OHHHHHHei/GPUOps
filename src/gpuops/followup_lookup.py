"""Compact, read-only lookup of saved follow-ups by run ID."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from gpuops.followup_delivery import adapter_session_id
from gpuops.followup_groups import GroupRecord, GroupStore, summarize_group
from gpuops.followup_registration import current_sessions
from gpuops.followups import Followup, FollowupStore
from gpuops.local_index import IDLE_INDEX, LocalIndex
from gpuops.watch import JobKey

# Events in these states can still reach, or be waiting unread in, the target chat.
_ACTIVE_EVENTS = {"ready", "sending", "delivery_unknown", "queued"}


class IdleFollowups(LocalIndex):
    """An idle checker's last clean scan. Job lookups still read the matching files."""

    unacknowledged: int
    groups: dict[str, list[str]]
    standalone: dict[str, list[str]]

    @classmethod
    def current(cls, root: Path) -> IdleFollowups | None:
        return cls.load(root / IDLE_INDEX, root / "records", root / "groups")

    @classmethod
    def remember(cls, root: Path, records: list[Followup], groups: list[GroupRecord]) -> None:
        by_run: dict[str, list[str]] = {}
        standalone: dict[str, list[str]] = {}
        known = {group.id for group in groups}
        for group in groups:
            for member in group.members:
                by_run.setdefault(member.run_id, []).append(group.id)
        for event in records:
            if event.group_id not in known:
                for job in _covered_jobs(event):
                    if isinstance(run_id := job.get("run_id"), str):
                        standalone.setdefault(run_id, []).append(event.id)
        cls(
            unacknowledged=sum(row.status == "queued" for row in records),
            groups=by_run,
            standalone=standalone,
        ).save(root / IDLE_INDEX, root / "records", root / "groups")


def current_chat_followups(jobs: list[JobKey]) -> list[str]:
    """Warn a local waiter only about messages bound to this same chat."""
    from gpuops.background import Background

    background = Background()
    if not background.followup_root.is_dir():
        return []
    try:
        sessions = current_sessions()
    except ValueError:
        # An ambiguous chat cannot be matched. Waiting itself needs no chat.
        return []
    if not sessions:
        return []
    wanted = {(target.server_id, run_id) for target, run_id in jobs}
    result = lookup_by_run(
        background.event_store(), background.group_store(), (run_id for _, run_id in jobs)
    )
    return [
        row["id"]
        for row in [*result["groups"], *result["followups"]]
        if row["active"]
        and row["resume"]
        and (row["harness"], adapter_session_id(row["harness"], row["thread_id"])) in sessions
        and any((job["server_id"], job["run_id"]) in wanted for job in row["jobs"])
    ]


def lookup_by_run(
    events: FollowupStore, groups: GroupStore, run_ids: Iterable[str]
) -> dict[str, Any]:
    """Find registrations covering any run ID without exposing actions or SSH hosts."""
    wanted = set(run_ids)
    index = IdleFollowups.current(events.directory.parent)
    if index is not None:
        try:
            group_records = [
                groups.get(i)
                for i in sorted({i for key in wanted for i in index.groups.get(key, ())})
            ]
            event_records = [
                events.get(i)
                for i in sorted({i for key in wanted for i in index.standalone.get(key, ())})
            ]
            invalid_groups: list[dict[str, str]] = []
            invalid_events: list[dict[str, str]] = []
        except (OSError, ValueError):
            index = None
    if index is None:
        group_records, invalid_groups = groups.scan()
        event_records, invalid_events = events.scan()

    group_rows = [
        _group_row(group, events, wanted)
        for group in group_records
        if any(member.run_id in wanted for member in group.members)
    ]
    # An event normally appears under its group. Show it here for old single-job
    # registrations, and when the group record is missing or unreadable.
    readable_groups = {group.id for group in group_records}
    event_rows = []
    for event in event_records:
        if event.group_id not in readable_groups:
            row = _event_row(event, wanted)
            if row["jobs"]:
                event_rows.append(row)

    matched = {job["run_id"] for row in [*group_rows, *event_rows] for job in row["jobs"]}
    return {
        "run_ids": sorted(wanted),
        "groups": group_rows,
        "followups": event_rows,
        "unmatched_run_ids": sorted(wanted - matched),
        "invalid_records": [
            _invalid_row(kind, Path(row["path"]), wanted)
            for kind, rows in (("group", invalid_groups), ("event", invalid_events))
            for row in rows
        ],
    }


def _group_row(group: GroupRecord, events: FollowupStore, wanted: set[str]) -> dict[str, Any]:
    summary = summarize_group(group, events)
    jobs = [
        {
            "run_id": member.run_id,
            "server_id": member.server_id,
            "status": member.job.status.value if member.job is not None else None,
            "event_id": member.event_id or group.event_id,
        }
        for member in group.members
        if member.run_id in wanted
    ]
    related = {job["event_id"] for job in jobs}
    event_rows = [
        {"id": row["id"], "status": row["status"], "queued_at": row.get("queued_at")}
        for row in summary["events"]
        if row["id"] in related
    ]
    return {
        "id": group.id,
        "name": group.name,
        "status": summary["status"],
        # A pending event has not been created; stopping the group prevents it.
        "active": any(
            row["status"] in _ACTIVE_EVENTS or (row["status"] == "pending" and not group.stopped)
            for row in event_rows
        ),
        **{
            key: summary[key]
            for key in ("mode", "resume", "notify", "harness", "thread_id", "created_at")
        },
        "job_count": len(group.members),
        "unfinished_jobs": sum(
            member.job is None or not member.job.status.terminal for member in group.members
        ),
        "jobs": jobs,
        "events": event_rows,
    }


def _covered_jobs(event: Followup) -> list[dict[str, Any]]:
    trigger = {
        "run_id": event.run_id,
        "server_id": event.server_id,
        "status": event.job.status.value if event.job is not None else None,
    }
    # Per-job events also snapshot their siblings, but only cover the trigger.
    return (event.outcomes or [trigger]) if event.mode == "all_terminal" else [trigger]


def _event_row(event: Followup, wanted: set[str]) -> dict[str, Any]:
    covered = _covered_jobs(event)
    return {
        "id": event.id,
        "group_id": event.group_id,
        "status": event.status,
        "active": event.status in _ACTIVE_EVENTS,
        **event.model_dump(
            mode="json",
            include={
                "mode",
                "resume",
                "notify",
                "harness",
                "thread_id",
                "created_at",
                "queued_at",
            },
        ),
        "job_count": len(covered),
        "jobs": [
            {key: job.get(key) for key in ("run_id", "server_id", "status")}
            for job in covered
            if job.get("run_id") in wanted
        ],
    }


def _invalid_row(kind: str, path: Path, wanted: set[str]) -> dict[str, Any]:
    """Name an unreadable record without quoting its contents in the error."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    return {
        "kind": kind,
        "id": path.stem,
        "mentioned_run_ids": sorted(run_id for run_id in wanted if f'"{run_id}"' in text),
    }
