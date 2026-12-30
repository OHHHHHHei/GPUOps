"""Prepare and run CLI submission plans, retaining single-job semantics."""

from __future__ import annotations

import argparse
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from gpuops.batches import BatchItem, BatchStore
from gpuops.cli_errors import error_payload
from gpuops.config import select_client_targets
from gpuops.contracts import validate_run_id
from gpuops.control import (
    ControlClient,
    RemoteTarget,
    RemoteTransport,
    SubmissionJournal,
    SubmissionResult,
    SubmissionState,
)
from gpuops.models import JOB_EMAIL_POLICY_KEY, JobSpec, validate_new_submission


def read_spec(path: str, args: argparse.Namespace) -> JobSpec:
    raw = sys.stdin.read() if path == "-" else Path(path).read_text()
    spec = JobSpec.model_validate_json(raw)
    spec.metadata.pop("gpuops.batch_id", None)
    spec.metadata.pop("gpuops.batch_index", None)
    if args.email == "default":
        spec.metadata.pop(JOB_EMAIL_POLICY_KEY, None)
    elif args.email is not None:
        spec.metadata[JOB_EMAIL_POLICY_KEY] = args.email
    if args.server is not None:
        spec.resources.host = args.server
    return spec


async def _submit(
    spec: JobSpec,
    run_id: str | None,
    transport: RemoteTransport,
    journal: SubmissionJournal,
    *,
    planned: bool,
) -> dict[str, Any]:
    started = False
    try:
        # An existing intent is pinned to the journal's SSH target, even after
        # the server alias has been removed from the live registry.
        targets = []
        started = run_id is not None
        if not run_id or not journal.get(run_id):
            started = False
            server_ids = None if spec.resources.host == "auto" else [spec.resources.host]
            targets = [
                RemoteTarget(target.id, target.ssh_host)
                for target in select_client_targets(server_ids)
            ]
        client = ControlClient(targets, transport, journal)
        started = True
        submitted = await client.submit(spec, run_id=run_id, planned=planned)
        return {"ok": True, **submission_payload(submitted, include_job=not planned)}
    except (OSError, RuntimeError, ValueError) as error:
        return error_payload(error, operation="submit", run_id=run_id, submission_started=started)


async def submit_single(
    args: argparse.Namespace, transport: RemoteTransport, journal: SubmissionJournal
) -> dict[str, Any]:
    try:
        spec = read_spec(args.job_files[0], args)
        if args.run_id is not None:
            validate_run_id(args.run_id)
    except (OSError, RuntimeError, ValueError) as error:
        return error_payload(error, operation="submit", run_id=args.run_id)
    return await _submit(spec, args.run_id, transport, journal, planned=False)


def plan_item(path: str, args: argparse.Namespace) -> BatchItem:
    identity = uuid4().hex
    try:
        spec = read_spec(path, args)
        validate_new_submission(spec)
        return BatchItem(file=path, run_id=f"{spec.id}-{identity}", spec=spec)
    except (OSError, RuntimeError, ValueError) as error:
        return BatchItem(file=path, run_id=identity, error=error_payload(error, operation="submit"))


def _progress(line: str) -> None:
    with suppress(OSError):
        print(line, file=sys.stderr, flush=True)


async def submit_batch(
    args: argparse.Namespace, transport: RemoteTransport, store: BatchStore
) -> dict[str, Any]:
    offset = 0
    if args.command == "submit":
        items = [plan_item(path, args) for path in args.job_files]
        batch = store.append(args.batch, items)
        offset = len(batch.items) - len(items)
    else:
        batch = store.get(args.batch_id)
    _progress(f"batch {batch.batch_id}")
    if offset:
        _progress(
            f"Appending new runs to {offset} existing entries. "
            f"For recovery use gpuops batch resume {batch.batch_id} --json"
        )
    submissions = []
    for index, item in enumerate(batch.items[offset:], offset):
        if item.spec is None:
            assert item.error is not None
            result = item.error
        else:
            result = await _submit(item.spec, item.run_id, transport, store.journal, planned=True)
            if not result["ok"]:
                try:
                    store.set_error(batch.batch_id, index, result)
                except (OSError, ValueError) as error:
                    result["journal_warning"] = f"could not record the last batch error: {error}"
        submissions.append({"index": index + 1, "file": item.file, "run_id": item.run_id, **result})
        state = SubmissionState(result["submission_state"]).value
        position = f"[{index + 1}/{len(batch.items)}]"
        if args.as_json and not args.full and result["ok"]:
            _progress(f"{position} {state}")
        else:
            _progress(f"{position} {item.file}  {state}  {item.run_id}")
    return {
        "batch_id": batch.batch_id,
        "count": len(batch.items),
        "submissions": submissions,
        "resume_command": ["gpuops", "batch", "resume", batch.batch_id, "--json"]
        if any(
            item.spec and not row["ok"]
            for item, row in zip(batch.items[offset:], submissions, strict=True)
        )
        else None,
    }


def submission_payload(submitted: SubmissionResult, *, include_job: bool = True) -> dict[str, Any]:
    payload = {
        "run_id": submitted.run_id,
        "server_id": submitted.target.server_id,
        "submission_state": "accepted",
        "durable": True,
        "reconciled": submitted.reconciled,
    }
    if include_job:
        payload["job"] = submitted.record.model_dump(mode="json")
    elif submitted.record.output_disk_at_submission is not None:
        payload["output_disk_at_submission"] = (
            submitted.record.output_disk_at_submission.model_dump(mode="json")
        )
    if submitted.journal_warning:
        payload["journal_warning"] = submitted.journal_warning
    return payload
