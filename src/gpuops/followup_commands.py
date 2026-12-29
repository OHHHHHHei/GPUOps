"""CLI interfaces and user-level scheduling for session follow-ups."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from pydantic import ValidationError

from gpuops.cli_errors import error_payload, print_error
from gpuops.cli_output import (
    PAGE_SIZE,
    Row,
    add_detail,
    interim_job,
    outcomes_view,
    page_info,
    pick,
    preview,
    print_json,
)
from gpuops.contracts import validate_run_id
from gpuops.file_io import atomic_write_bytes
from gpuops.followups import Followup, FollowupStore, pending_email

if TYPE_CHECKING:
    from gpuops.background import Background


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "followup", help="completion events, groups, and original-session follow-ups"
    )
    commands = parser.add_subparsers(dest="followup_command", required=True)
    register_command = commands.add_parser("register", help="resume this chat after jobs finish")
    source = register_command.add_mutually_exclusive_group(required=True)
    source.add_argument("file", nargs="?", help="gpuops.followup/v1 JSON, or - for stdin")
    source.add_argument("--batch", metavar="ID", help="snapshot an accepted local batch")
    source.add_argument("--run-id", action="append", dest="run_ids", help="repeat for each run")
    register_command.add_argument("--server", help="server for runs with no local journal entry")
    register_command.add_argument("--action", help="optional instructions for --run-id or --batch")
    register_command.add_argument("--json", action="store_true", dest="as_json")
    add_detail(register_command)
    configure = commands.add_parser(
        "configure", help="configure follow-up email once on this client"
    )
    configure.add_argument("--email-config", type=Path, required=True)
    configure.add_argument("--json", action="store_true", dest="as_json")
    adapter = commands.add_parser("adapter", help="configure an external Harness delivery adapter")
    adapter.add_argument("name")
    adapter.add_argument("file", type=Path)
    adapter.add_argument("--json", action="store_true", dest="as_json")
    for name in (
        "show",
        "stop",
        "retry",
        "acknowledge",
        "complete",
        "resolve",
        "list",
        "enable",
        "disable",
        "check",
        "capabilities",
        "schema",
    ):
        command = commands.add_parser(name)
        if name in {"show", "stop", "retry", "acknowledge", "complete", "resolve"}:
            command.add_argument("followup_id")
        if name == "show":
            view = command.add_mutually_exclusive_group()
            add_detail(view)
            view.add_argument(
                "--context-only", action="store_true", help="read only the registered context"
            )
            view.add_argument(
                "--receipt-only",
                action="store_true",
                help="inspect delivery and receipt state without acknowledging an event",
            )
        elif name in {"stop", "retry", "acknowledge", "complete", "list"}:
            add_detail(command, paged=name == "list")
        if name == "complete":
            command.add_argument("--summary", required=True)
            command.add_argument(
                "--needs-user",
                action="store_true",
                help="flag a user decision in the project recap",
            )
        if name in {"acknowledge", "complete", "retry"}:
            command.add_argument("--session", help="original session ID for an external Harness")
        if name == "list":
            command.add_argument(
                "--run-id",
                action="append",
                dest="run_ids",
                metavar="RUN_ID",
                help="show a compact summary for this job only; repeat for a batch",
            )
        command.add_argument("--json", action="store_true", dest="as_json")


def prepare_delivery(root: Path, *, harness: str | None = "codex-desktop") -> None:
    if sys.platform != "darwin":
        raise ValueError("automatic follow-up scheduling currently requires macOS")
    if harness == "codex-desktop":
        executable = shutil.which("codex")
        if executable is None:
            raise ValueError("install a Codex CLI with the queue command first")
        # Codex prints its top-level help with status 0 for unknown subcommands.
        result = subprocess.run(
            [executable, "queue", "--help"], capture_output=True, text=True, timeout=10
        )
        if result.returncode or not _supports_queue(result.stdout):
            raise ValueError("the installed Codex CLI does not support queue")
        settings = {
            "executable": executable,
            "codex_home": str(
                Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser().resolve()
            ),
        }
        atomic_write_bytes(root / "codex.json", json.dumps(settings).encode())
    elif harness in {"claude-desktop", "antigravity"}:
        # The desktop adapter discovers the live session at delivery time.
        # An offline app must not prevent durable registration.
        return
    elif harness is not None:
        from gpuops.followup_delivery import load_adapters

        if harness not in load_adapters():
            raise ValueError(_missing_adapter(harness))


def _missing_adapter(harness: str) -> str:
    return f"follow-up is unbound: configure the {harness!r} Harness adapter before registering"


def _supports_queue(help_text: str) -> bool:
    return "Usage: codex queue" in help_text and "--thread" in help_text


def _receipt(row: Row) -> Row:
    return pick(
        row,
        "id",
        "status",
        "first_receipt",
        "needs_user",
        "error",
        "email_error",
        "email_sent_at",
        "email_next_attempt_at",
        "background_error",
        "background_message",
    )


def _delivery_status(row: Row) -> Row:
    """Return evidence of receipt without replaying an action or granting ownership."""
    if "members" in row:
        summary = _group_view(row, "list")
        return {
            **pick(summary, "id", "status", "job_count", "event_counts", "has_errors"),
            "needs_user": any(e.get("needs_user") for e in row["events"]),
        }
    status = {k: row[k] for k in ("id", "status", "received_at", "needs_user")}
    if row.get("error") or row.get("email_error"):
        status["has_errors"] = True
    return status


def _acknowledgement(event: Followup, result: Row) -> Row:
    receipt = _receipt(result)
    if not result["first_receipt"]:
        return {**receipt, **preview(pick(result, "summary"), "summary")}

    rows = event.trigger_outcomes()
    receipt.update(pick(result, "mode", "workspace", "action"))
    batch = rows[0].get("batch_id")
    if batch and event.mode == "all_terminal" and all(r.get("batch_id") == batch for r in rows):
        receipt["batch_id"] = batch
    jobs = [interim_job(row) for row in rows]
    if len(jobs) > PAGE_SIZE:
        # Large groups need the exceptions first. Use the event, not the
        # current batch membership, to recover the complete original group.
        receipt["counts"] = dict(Counter(j.get("status") or "unknown" for j in jobs))
        warnings = ("observation", "observation_error", "console_incomplete", "result_path_reused")
        jobs = [
            j for j in jobs if j.get("status") != "succeeded" or any(j.get(k) for k in warnings)
        ]
        jobs.sort(key=lambda j: j.get("status") == "succeeded")
        jobs = jobs[:PAGE_SIZE]
        receipt["omitted_outcomes"] = len(rows) - len(jobs)
    receipt["outcomes"] = jobs
    if len(rows) > PAGE_SIZE:
        receipt["details_command"] = f"gpuops followup show {event.id} --json"
    elif event.context:
        receipt["details_command"] = f"gpuops followup show {event.id} --context-only --json"
    guidance = (
        "Reuse prior analysis. Verify current results within scope, report here, then complete."
    )
    if len(rows) > PAGE_SIZE:
        guidance = "Read details for the original group. " + guidance
    if any(row.get("result_path_reused") for row in rows):
        guidance += " Shared result path. Check which run wrote it."
    receipt["guidance"] = guidance
    receipt["complete_command"] = (
        f"gpuops followup complete {event.receipt_target()} --summary '<findings>' --json"
    )
    return receipt


def _group_view(group: Row, action: str) -> Row:
    events = group["events"]
    result = pick(
        group,
        "id",
        "name",
        "status",
        "mode",
        "harness",
        "resume",
        "notify",
        "batch_id",
        "skipped_indices",
        "armed",
        "existing_followup_ids",
        "background_error",
        "background_message",
    )
    result["job_count"] = len(group["members"])
    if action == "list":
        result.update(
            created_at=group["created_at"],
            event_counts=dict(Counter(event["status"] for event in events)),
        )
        if any(e.get("error") or e.get("email_error") for e in events) or any(
            m.get("error") for m in group["members"]
        ):
            result["has_errors"] = True
    elif action == "show":
        result.update(
            pick(
                group,
                "action",
                "thread_id",
                "workspace",
                "context",
                "created_at",
                "completed",
                "all_terminal",
                "stopped",
            )
        )
        result.update(
            outcomes_view(
                [
                    {k: v for k, v in member.items() if k != "ssh_host"}
                    for member in group["members"]
                ],
                key="members",
            )
        )
        result["events"] = [
            {**_receipt(e), **pick(e, "summary", "queued_at", "received_at", "completed_at")}
            for e in events
        ]
    elif len(events) == 1:
        result["events"] = [_receipt(events[0])]
    else:
        result["event_counts"] = dict(Counter(event["status"] for event in events))
    return result


def _list_page(store: FollowupStore, root: Path, offset: int, limit: int) -> Row:
    from gpuops.followup_groups import GroupStore, summarize_group

    events, invalid = store.scan()
    groups, bad_groups = GroupStore(root / "groups").scan()
    # Page before expanding groups. A group and its events occupy one place.
    group_ids = {g.id for g in groups}
    entries = [(g.created_at, g.id, g, None) for g in groups] + [
        (e.created_at, e.id, None, e) for e in events if e.group_id not in group_ids
    ]
    entries.sort(key=lambda item: item[:2], reverse=True)
    page = entries[offset : offset + limit]
    return {
        **page_info(len(entries), offset, limit),
        "event_counts": dict(Counter(event.status for event in events)),
        "groups": [_group_view(summarize_group(g, store), "list") for _, _, g, _ in page if g],
        "followups": [
            e.model_dump(
                mode="json",
                exclude_none=True,
                include={
                    "id",
                    "run_id",
                    "server_id",
                    "status",
                    "created_at",
                    "harness",
                    "group_id",
                },
            )
            for _, _, _, e in page
            if e
        ],
        "invalid_records": [Path(r["path"]).name for r in (*invalid, *bad_groups)],
    }


def _output(args: argparse.Namespace, result: Row) -> None:
    action = args.followup_command
    if not getattr(args, "full", False):
        if action == "show" and args.receipt_only:
            result = _delivery_status(result)
        elif "members" in result:
            result = _group_view(result, action)
        elif action == "show" and not args.context_only:
            result = {
                **_receipt(result),
                **pick(
                    result,
                    "group_id",
                    "run_id",
                    "server_id",
                    "mode",
                    "harness",
                    "thread_id",
                    "workspace",
                    "action",
                    "context",
                    "notify",
                    "resume",
                    "summary",
                    "created_at",
                    "queued_at",
                    "completed_at",
                ),
                "received_at": result["received_at"],
                **outcomes_view(result["outcomes"], key="outcomes"),
            }
        elif action in {"complete", "stop", "retry"}:
            result = _receipt(result)
    print_json({"ok": True, **result}, pretty=not args.as_json)


def run_command(args: argparse.Namespace) -> int:
    from gpuops.background import PAUSED_MESSAGE, Background

    background = Background()
    store = background.event_store()
    root = background.followup_root
    result: dict[str, Any]
    try:
        action = args.followup_command
        if action == "check":
            result = asyncio.run(background.run_round(followup_only=True))
            if result.get("reason") == "followups_paused":
                result["message"] = PAUSED_MESSAGE
        elif action == "register":
            result = register_group(args, store, background)
            if background.sync_error:
                result["background_error"] = (
                    f"registration saved, but the background checker did not load: "
                    f"{background.sync_error}; run `gpuops followup enable` to retry"
                )
        elif action == "adapter":
            with store.lock():
                result = configure_or_describe(args)
                if background.followups_enabled():
                    background.sync_locked(store)
        elif action in {"configure", "capabilities", "schema"}:
            result = configure_or_describe(args)
        elif action == "list" and args.run_ids:
            from gpuops.followup_groups import GroupStore
            from gpuops.followup_lookup import lookup_by_run

            run_ids = {validate_run_id(run_id) for run_id in args.run_ids}
            result = lookup_by_run(store, GroupStore(root / "groups"), run_ids)
        elif action == "list" and not args.full:
            result = _list_page(store, root, args.offset or 0, args.limit or PAGE_SIZE)
        elif action == "list":
            from gpuops.followup_groups import GroupStore, summarize_group

            followups, invalid = store.scan()
            groups, invalid_groups = GroupStore(root / "groups").scan()
            result = {
                "followups": [
                    row.model_dump(mode="json", exclude={"job", "message"}) for row in followups
                ],
                "groups": [summarize_group(group, store) for group in groups],
                "invalid_records": [*invalid, *invalid_groups],
            }
        elif action in {"enable", "disable"}:
            enabled = action == "enable"
            if enabled and sys.platform != "darwin":
                raise ValueError("automatic follow-up scheduling currently requires macOS")
            with store.lock():
                background.set_switch_locked("followups", enabled)
                background.sync_locked(store)
            result = {"enabled": enabled}
        elif action == "resolve":
            with store.lock():
                event = store.get(args.followup_id)
                if event.status != "completed":
                    raise ValueError("only completed follow-ups can have a decision resolved")
                event.needs_user = False
                store.save(event)
                result = {"id": event.id, "needs_user": False}
        elif action in {"acknowledge", "complete"}:
            followup, first_receipt = store.acknowledge(
                args.followup_id,
                summary=getattr(args, "summary", None),
                session_id=args.session,
                needs_user=getattr(args, "needs_user", False),
            )
            result = followup.model_dump(mode="json")
            if action == "acknowledge":
                result["first_receipt"] = first_receipt
                if not args.full:
                    result = _acknowledgement(followup, result)
            if (
                action == "complete"
                and followup.notify == "analysis_complete"
                and pending_email(followup)
            ):
                with store.lock():
                    _schedule_existing_work(background, store, result)
        elif action in {"show", "stop", "retry"}:
            from gpuops.followup_groups import GroupStore, stop_group, summarize_group

            group_store = GroupStore(root / "groups")
            is_group = (
                action != "retry"
                and (group_store.directory / f"{UUID(args.followup_id)}.json").exists()
            )
            if action == "show" and args.context_only:
                record = (group_store if is_group else store).get(args.followup_id)
                _output(args, {"context": record.context})
                return 0
            if action == "show" and args.receipt_only and not is_group:
                record = store.get(args.followup_id)
                _output(
                    args,
                    record.model_dump(
                        mode="json", exclude={"job", "message", "context", "outcomes"}
                    ),
                )
                return 0
            if is_group:
                result = (
                    stop_group(group_store, store, args.followup_id)
                    if action == "stop"
                    else summarize_group(group_store.get(args.followup_id), store)
                )
                if action == "stop":
                    with store.lock():
                        background.sync_locked(store)
                _output(args, result)
                return 0
            with store.lock():
                followup = store.get(args.followup_id)
                if action == "retry":
                    if followup.status != "delivery_unknown":
                        raise ValueError(
                            "retry requires delivery_unknown; ordinary failures retry automatically"
                        )
                    from gpuops.followup_registration import validate_receipt_session

                    validate_receipt_session(followup.harness, followup.thread_id, args.session)
                    followup.status = "ready"
                    followup.error = None
                    store.save(followup)
                if action == "stop":
                    pending_email_only = (
                        followup.status == "observed" and followup.email_sent_at is None
                    )
                    if followup.status not in {"ready", "stopped"} and not pending_email_only:
                        raise ValueError(
                            "delivery has already started; stop cannot recall a queued chat message"
                        )
                    followup.status = "stopped"
                    store.save(followup)
                result = followup.model_dump(mode="json")
                if action == "retry":
                    _schedule_existing_work(background, store, result)
                elif action == "stop":
                    background.sync_locked(store)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        payload = error_payload(error)
        if action == "show" and args.receipt_only:
            if isinstance(error, FileNotFoundError):
                payload["error"] = "No local record yet. Check the group ID for pending events."
            elif isinstance(error, (OSError, ValidationError)):
                payload["error"] = "Could not read the saved follow-up. Check the local record."
        print_error(payload, as_json=args.as_json)
        return 1
    _output(args, result)
    return 0


def _schedule_existing_work(
    background: Background, store: FollowupStore, result: dict[str, Any]
) -> None:
    from gpuops.background import PAUSED_MESSAGE

    if background.followups_enabled():
        background.sync_locked(store)
    else:
        result["background_message"] = PAUSED_MESSAGE


def register_group(args: argparse.Namespace, store: FollowupStore, background: Background) -> Row:
    from gpuops.followup_delivery import read_email_settings
    from gpuops.followup_groups import DEFAULT_ACTION, RemoteJob, create_group, summarize_group
    from gpuops.followup_lookup import current_chat_followups
    from gpuops.followup_registration import FollowupRequest, resolve_target
    from gpuops.watch import JobReference, resolve_jobs

    if args.file is not None:
        raw = sys.stdin.read() if args.file == "-" else Path(args.file).expanduser().read_text()
        request = FollowupRequest.model_validate_json(raw)
    else:
        request = FollowupRequest(
            batch_id=args.batch,
            jobs=[
                JobReference(run_id=run_id, server_id=args.server)
                for run_id in dict.fromkeys(args.run_ids or [])
            ],
            action=DEFAULT_ACTION if args.action is None else args.action,
        )
    harness, thread_id, workspace = resolve_target(request.target, resume=request.resume)
    if request.batch_id:
        from gpuops.batches import local_batches

        jobs, skipped = local_batches().accepted_jobs(request.batch_id)
    else:
        jobs = resolve_jobs(request.jobs)
    members = [
        RemoteJob(run_id=run_id, server_id=target.server_id, ssh_host=target.ssh_host)
        for target, run_id in jobs
    ]
    if request.notify != "none" and read_email_settings() is None:
        raise ValueError("configure follow-up email before registering an email notification")
    prepare_delivery(background.followup_root, harness=harness if request.resume else None)
    overlaps = current_chat_followups(jobs) if args.file is None else []
    group = create_group(
        background.group_store(),
        store,
        members,
        thread_id=thread_id,
        workspace=workspace,
        action=request.action,
        mode=request.mode,
        harness=harness,
        notify=request.notify,
        resume=request.resume,
        context=request.context,
        name=request.name,
        shortcut=args.file is None,
        on_registered=lambda: background.enable_followups_locked(store),
    )
    result = summarize_group(group, store)
    if request.resume:
        pending = any(e["status"] in {"pending", "ready"} for e in result["events"])
        if pending and not background.sync_error:
            try:
                if not background.is_loaded():
                    background.sync_error = "background service is not loaded"
            except (OSError, subprocess.SubprocessError) as error:
                background.sync_error = str(error) or error.__class__.__name__
        result["armed"] = pending and not background.sync_error
    if other := [group_id for group_id in overlaps if group_id != group.id]:
        result["existing_followup_ids"] = other
    if request.batch_id:
        result.update(batch_id=request.batch_id, skipped_indices=skipped)
    return result


def configure_or_describe(args: argparse.Namespace) -> dict[str, Any]:
    from gpuops.followup_delivery import (
        adapter_capabilities,
        configure_adapter,
        configure_email,
        read_email_settings,
    )
    from gpuops.followup_registration import FollowupRequest, detect_origin

    if args.followup_command == "schema":
        return {"schema": FollowupRequest.model_json_schema()}
    if args.followup_command == "configure":
        email = configure_email(args.email_config)
        return {"email_configured": True, "email_recipient": email.recipient}
    if args.followup_command == "adapter":
        adapter = configure_adapter(args.name, args.file)
        return {"adapter": args.name, "idempotent": adapter.idempotent}
    settings = read_email_settings()
    adapters = adapter_capabilities()
    result: Row = {
        "api_version": "gpuops.followup/v1",
        "event_api_version": "gpuops.completion/v1",
        "modes": ["per_job", "all_terminal"],
        "notification_phases": ["none", "terminal", "analysis_complete"],
        "adapters": adapters,
        "email_configured": settings is not None,
        "background_platform": "macos",
        "codex_unloaded_session_wakeup": False,
    }
    try:
        origin = detect_origin()
    except ValueError as error:
        result["origin_error"] = str(error)
    else:
        if origin:
            harness, _ = origin
            result["detected_harness"] = harness
            if not any(item["name"] == harness for item in adapters):
                result["origin_error"] = _missing_adapter(harness)
    return result
