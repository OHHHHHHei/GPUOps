"""Small, task-specific views for the terminal. Never project stored records or RPCs."""

from __future__ import annotations

import argparse
import json
from typing import Any

from gpuops.models import WORKLOADS

Row = dict[str, Any]
PAGE_SIZE = 10
PHASE_LIMIT = 32


def print_json(value: Any, *, pretty: bool = False) -> None:
    print(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
        )
    )


def add_detail(parser: argparse._ActionsContainer, *, paged: bool = False) -> None:
    parser.add_argument("--full", action="store_true", help="include the full diagnostic record")
    if paged:
        parser.add_argument("--limit", type=int, help="summary page size (default: 10)")
        parser.add_argument("--offset", type=int, help="start at this summary index (default: 0)")


def page_info(total: int, offset: int, limit: int) -> Row:
    return {"total": total, "next_offset": offset + limit if offset + limit < total else None}


def pick(row: Row, *keys: str) -> Row:
    """Omit absent optional fields only. Zero and false are evidence."""
    return {key: row[key] for key in keys if row.get(key) is not None}


def monitor(rows: list[Row]) -> list[Row]:
    result = []
    for row in rows:
        host = {"server": pick(row["server"], "id"), **pick(row, "online", "error", "error_code")}
        if worker := row.get("worker"):
            host["worker"] = pick(worker, "reachable", "ready", "release", "error", "error_code")
            if not worker["ready"]:
                host["worker"].update(pick(worker, "reason"))
        if data := row.get("data"):
            cards = []
            for gpu in data.get("gpus", []):
                card = pick(
                    gpu,
                    "index",
                    "name",
                    "idle",
                    "memory.total",
                    "memory.used",
                    "utilization.gpu",
                    "error",
                    "error_code",
                )
                if gpu.get("processes") is not None:
                    card["process_count"] = len(gpu["processes"])
                if hold := gpu.get("hold"):
                    card["hold"] = pick(
                        hold,
                        "status",
                        "memory_mib",
                        "minutes",
                        "expires_at",
                        "message",
                        "available_after_release_mib",
                        "exclusive_after_release",
                    )
                if capacity := gpu.get("capacity"):
                    card["capacity"] = {
                        "available_memory_mib": capacity.get("available_memory_mib")
                    }
                    if capacity.get("jobs"):
                        card["capacity"]["jobs"] = capacity["jobs"]
                cards.append(card)
            host["data"] = {
                **pick(data, "collected_at", "max_jobs_per_gpu", "error", "error_code"),
                "gpus": cards,
            }
        result.append(host)
    return result


def summary(job: Row) -> Row:
    row = pick(job, "server_id", "run_id", "project", "name", "status", "started_at", "finished_at")
    if job.get("allocated_gpus"):
        row["allocated_gpus"] = job["allocated_gpus"]
    if not job.get("finished_at"):
        row.update(pick(job, "exclusive", "memory_mib", "expected_duration"))
        if not job.get("started_at"):
            row.update(pick(job, "created_at", "priority", "requested_gpus"))
    return row


def compact_job(record: Row, *, detail: bool) -> Row:
    job = pick(
        record,
        "run_id",
        "status",
        "finished_at",
        "failure_reason",
        "launch_error",
        "cancel_requested_at",
        "cancel_reason",
    )
    if record.get("finished_at"):
        job["exit_code"] = record.get("exit_code")
    if record.get("console_incomplete"):
        job["console_incomplete"] = True
    if not detail:
        job.update(pick(record, "output_disk_at_submission"))
        return job
    job.update(pick(record, "created_at"))
    spec = record["spec"]
    if (workload := spec["metadata"].get("workload")) in WORKLOADS:
        job["workload"] = workload
    if revision := spec["metadata"].get("revision"):
        job["code_revision"] = revision
    job["spec"] = pick(spec, "id", "project", "working_directory")
    job["spec"]["resources"] = pick(
        spec["resources"], "gpu_count", "memory_mib", "exclusive", "gpus"
    )
    if meta := pick(
        spec["metadata"],
        "name",
        "variant",
        "purpose",
        "seed",
        "result_path",
        "gpuops.batch_id",
        "gpuops.batch_index",
    ):
        job["spec"]["metadata"] = meta
    if allocation := record.get("allocation"):
        job["allocation"] = pick(allocation, "gpu_indices")
    if launch := record.get("launch"):
        job["launch"] = pick(launch, "pid", "started_at")
    if schedule := pick(spec["schedule"], "not_before", "deadline", "expected_duration"):
        job["spec"]["schedule"] = schedule
    return job


def _compact_compute(compute: Row) -> Row:
    phases = compute.get("phases", [])
    if len(phases) <= PHASE_LIMIT:
        return compute
    return {
        **compute,
        "phases": phases[-PHASE_LIMIT:],
        "omitted_phases": len(phases) - PHASE_LIMIT,
    }


def explanation_view(explanation: Row, run_id: str) -> Row:
    details = dict(explanation.get("details", {}))
    for field in ("status", "failure_reason"):
        details.pop(field, None)
    if "compute" in details:
        details["compute"] = _compact_compute(details["compute"])
    # A running multi-GPU job appears in its own peers once per card.
    if blocked := details.get("blocked_gpus"):
        # Indices and blockers are already grouped by reason above.
        details["blocked_gpus"] = [
            pick(card, "gpu_index", "available_memory_mib", "max_jobs_per_gpu") for card in blocked
        ]
    if cards := details.get("gpus"):
        peers = [
            {"allocated_index": card["allocated_index"], "jobs": others}
            for card in cards
            if (others := [j for j in card["jobs"] if j["run_id"] != run_id])
        ]
        if peers:
            details["gpus"] = peers
        else:
            del details["gpus"]
    row = pick(explanation, "code", "next_action", "waiting")
    if explanation.get("waiting") or explanation.get("next_action") in {
        "free_disk_space",
        "check_output_directory",
    }:
        row.update(pick(explanation, "message", "observed_at"))
    if details:
        row["details"] = details
    return row


def outcome_view(row: Row) -> Row:
    """Shared by waits, batches and follow-up details. Keep unknown status/exit codes."""
    result = {k: v for k, v in row.items() if v is not None or k in ("status", "exit_code")}
    if not result.get("console_incomplete"):
        result.pop("console_incomplete", None)
    if row.get("status") not in ("succeeded", "failed", "cancelled"):
        result.pop("exit_code", None)
    if row.get("submission_state") == "accepted":
        result.pop("file", None)
    if metrics := row.get("metrics"):
        compute = metrics.get("compute", {})
        if compute.get("phases"):
            # Compare phase totals. Leave the separate latest interval to job and --full.
            result["metrics"] = {
                **metrics,
                "compute": pick(
                    _compact_compute(compute),
                    "gpu_count",
                    "omitted_phases",
                    "gpu_models",
                    "allows_sharing",
                    "observed_at",
                    "phases",
                    "possibly_incomplete",
                    "rejected_records",
                    "last_rejection",
                    "issue",
                    "issue_detail",
                ),
            }
    if observation := row.get("observation"):
        obs = pick(observation, "health", "result")
        if artifact := observation.get("result"):
            if artifact.get("path"):
                result.pop("result_path", None)
            if artifact.get("status") == "updated":
                obs["result"] = pick(artifact, "status", "path", "size_bytes", "modified_at")
        if history := observation.get("health_history"):
            obs["health_history_count"] = len(history)
        result["observation"] = obs
    return result


def outcomes_view(rows: list[Row], *, key: str = "jobs") -> Row:
    """Report shared context once. Keep per-run values if any row differs or is unknown."""
    items = [outcome_view(row) for row in rows]
    result: Row = {key: items}
    if len(items) > 1:
        for field in ("remote_workspace", "purpose", "batch_id", "code_revision", "workload"):
            first = items[0].get(field)
            if first and all(item.get(field) == first for item in items):
                result[field] = first
                for item in items:
                    del item[field]
    return result


def interim_job(row: Row) -> Row:
    """Keep actionable exceptions in short waits and first follow-up receipts."""
    result = outcome_view(row)
    if result.get("status") in {"failed", "cancelled", "cancel_requested"}:
        return result
    for key in (
        "remote_workspace",
        "purpose",
        "variant",
        "seed",
        "batch_id",
        "code_revision",
        "workload",
    ):
        result.pop(key, None)
    if not result.get("result_path_reused"):
        result.pop("result_path", None)
    obs = result.get("observation", {})
    if obs.get("health", {}).get("status") == "active":
        del obs["health"]
    if not result.get("result_path_reused") and obs.get("result", {}).get("status") in {
        "pending",
        "updated",
    }:
        del obs["result"]
    if not obs:
        result.pop("observation", None)
    return result


def preview(row: Row, key: str) -> Row:
    text = row.get(key)
    if text and len(text) > 160:
        return {**row, key: text[:160], key + "_truncated": True}
    return row


def recap_summary_view(payload: Row) -> Row:
    """Whole-window accounting only, independent of job and note pagination."""
    projects = []
    for project in payload["projects"]:
        if not project["count"]:
            continue
        entry = pick(project, "project", "count", "card_hours", "job_gpu_hours", "compute")
        if training := project["by_workload"].get("training"):
            entry["training_card_hours"] = training["card_hours"]
        if project["labeled_percent"] is not None:
            entry["labeled_percent"] = project["labeled_percent"]
        if failed := project["gpu_hours_by_status"].get("failed"):
            entry["failed_job_gpu_hours"] = failed
        projects.append(entry)
    # This view omits result checks, so its order must not depend on their issues.
    projects.sort(key=lambda entry: entry["project"])
    return {
        **pick(payload, "from", "to", "partial", "errors", "invalid_local_records"),
        "totals": pick(
            payload["totals"],
            "count",
            "counts",
            "card_hours",
            "job_gpu_hours",
            "by_workload",
            "labeled_percent",
            "gpu_hours_by_status",
            "gpu_hours_by_server",
            "compute",
        ),
        "projects": projects,
    }


def recap_view(payload: Row, offset: int, limit: int) -> Row:
    # A wider time window or additional projects should not multiply the page size.
    groups: dict[str, Row] = {}
    jobs: list[Row] = []
    notes: list[tuple[str, Row]] = []
    for project in payload["projects"]:
        name = project["project"]
        group = pick(
            project,
            "project",
            "count",
            "counts",
            "issues",
            "needs_user",
            "job_gpu_hours",
            "card_hours",
            "compute",
        )
        group.update(jobs=[], notes=[], note_count=len(project["notes"]))
        if project["jobs"]:
            purpose = project["jobs"][0].get("purpose")
            if purpose and all(j.get("purpose") == purpose for j in project["jobs"]):
                group.update(preview({"purpose": purpose}, "purpose"))
        groups[name] = group
        jobs.extend(project["jobs"])
        notes.extend((name, note) for note in project["notes"])

    jobs.sort(
        key=lambda j: (
            not j["finished_at"],
            bool(j["issues"]),
            j["finished_at"] or j["created_at"],
            j["server_id"],
            j["run_id"],
        ),
        reverse=True,
    )
    notes.sort(key=lambda pair: (pair[1]["needs_user"], pair[1]["at"], pair[1]["id"]), reverse=True)
    for job in jobs[offset : offset + limit]:
        row = pick(
            job,
            "server_id",
            "run_id",
            "batch_id",
            "name",
            "variant",
            "code_revision",
            "workload",
            "compute",
            "supervisor_exited_at",
            "status",
            "exit_code",
            "cancel_requested_at",
            "cancel_reason",
            "observation_error",
        )
        if job.get("purpose") and "purpose" not in groups[job["project"]]:
            row.update(preview({"purpose": job["purpose"]}, "purpose"))
        row["gpu_seconds"] = round(job["gpu_seconds"], 2)
        if job["issues"]:
            row["issues"] = job["issues"]
        obs = job.get("observation", {})
        if obs.get("health_history"):
            row["health_history_count"] = len(obs["health_history"])
        for key in ("health", "result"):
            if key in obs:
                row[key] = obs[key].get("status", "unknown")
        groups[job["project"]]["jobs"].append(row)
    for name, note in notes[offset : offset + limit]:
        groups[name]["notes"].append(preview(note, "summary"))
    return {
        **{k: v for k, v in payload.items() if k not in {"trend", "top_failures"}},
        "projects": list(groups.values()),
        "next_offset": page_info(max(len(jobs), len(notes)), offset, limit)["next_offset"],
    }


def control_view(args: argparse.Namespace, payload: Row) -> Row:
    if getattr(args, "full", False):
        return payload
    command = args.command
    if "job" in payload:
        job = compact_job(payload["job"], detail=command == "job")
        if "run_id" in payload:
            job.pop("run_id", None)
        payload = {**payload, "job": job}
        if "explanation" in payload:
            payload["explanation"] = explanation_view(payload["explanation"], job["run_id"])
    if command == "queue":
        return {
            **payload,
            "servers": [
                {**host, "jobs": [summary(job) for job in host["jobs"]]}
                for host in payload["servers"]
            ],
        }
    if command == "history":
        return {
            **pick(payload, "outcome", "servers"),
            "next_cursor": payload["next_cursor"],
            "jobs": [summary(job) for job in payload["jobs"]],
        }
    if command == "logs":
        return pick(
            payload,
            "server_id",
            "run_id",
            "content",
            "truncated",
            "console_incomplete",
            "returned_bytes",
            "hidden_reports",
        )
    if command == "fleet":
        servers = []
        for host in payload["servers"]:
            if result := host.get("result"):
                status = pick(
                    result, "ok", "status", "ready", "reason", "release", "error", "error_code"
                )
                if heartbeat := result.get("heartbeat"):
                    status["heartbeat"] = pick(
                        heartbeat, "heartbeat_at", "last_tick_error", "tick_failures"
                    )
                host = {**host, "result": status}
            servers.append(host)
        return {**payload, "servers": servers}
    if command == "recap":
        if getattr(args, "summary", False):
            return recap_summary_view(payload)
        return recap_view(payload, args.offset or 0, args.limit or PAGE_SIZE)
    if "batches" in payload:
        batches = payload["batches"]
        offset, limit = args.offset or 0, args.limit or PAGE_SIZE
        return {
            **payload,
            **page_info(len(batches), offset, limit),
            "batches": [
                preview(
                    pick(b, "batch_id", "projects", "count", "updated_at", "needs_user", "note"),
                    "note",
                )
                for b in batches[offset : offset + limit]
            ],
        }
    if "submissions" in payload:
        rows = [
            {
                key: value
                for key, value in row.items()
                if key != "durable" and (key != "reconciled" or value)
            }
            for row in payload["submissions"]
        ]
        return {**payload, "submissions": rows}
    if command == "watch" or (command == "wait" and payload.get("all_terminal") is False):
        return {**payload, "jobs": [interim_job(row) for row in payload["jobs"]]}
    if "jobs" in payload:
        return {**payload, **outcomes_view(payload["jobs"])}
    if command == "batch" and args.action == "note":
        return pick(payload, "batch_id", "needs_user", "note_at")
    return payload
