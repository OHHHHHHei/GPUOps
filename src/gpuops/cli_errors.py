"""Small, additive error contract for human and JSON command output."""

from __future__ import annotations

import shlex
import sys
from typing import Any

from pydantic import BaseModel, ValidationError

from gpuops.cli_output import print_json
from gpuops.control import HostSelectionError, SubmissionConflict
from gpuops.models import (
    JOB_EMAIL_POLICY_KEY,
    JobSpec,
    OutputDiskRequest,
    ResourceRequest,
    RuntimeSpec,
    ScheduleSpec,
    UnsupportedSubmissionOptions,
)

_MANIFEST_SECTIONS: dict[tuple[str | int, ...], type[BaseModel]] = {
    (): JobSpec,
    ("resources",): ResourceRequest,
    ("resources", "output_disk"): OutputDiskRequest,
    ("runtime",): RuntimeSpec,
    ("schedule",): ScheduleSpec,
}


class CommandError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _manifest_location(loc: tuple[str | int, ...], kind: str) -> tuple[str | int, ...]:
    """Keep schema paths and list indices, excluding user-defined map keys."""
    if kind == "extra_forbidden" and loc != ("tracking",):  # Public legacy field.
        return loc[:-1]
    if loc[:2] == ("runtime", "environment"):
        return loc[:2]
    if len(loc) > 1 and loc[0] == "metadata" and loc[1] not in ("workload", JOB_EMAIL_POLICY_KEY):
        return loc[:1]
    return loc


def error_payload(
    error: Exception,
    *,
    operation: str | None = None,
    run_id: str | None = None,
    submission_started: bool = False,
) -> dict[str, Any]:
    code = getattr(error, "code", None)
    if code is None:
        if isinstance(error, ValidationError):
            code = (
                "invalid_manifest"
                if operation in {"submit", "validate"} and not submission_started
                else "invalid_state"
            )
        elif isinstance(error, HostSelectionError):
            code = "host_unavailable"
        elif isinstance(error, SubmissionConflict):
            code = "run_id_conflict"
        elif isinstance(error, OSError):
            code = "io_error"
        elif isinstance(error, ValueError):
            code = "invalid_argument"
        else:
            code = "operation_failed"
    payload: dict[str, Any] = {"ok": False, "error_code": code}
    if isinstance(error, ValidationError):
        issues: list[dict[str, Any]] = [
            dict(item)
            for item in error.errors(include_input=False, include_url=False, include_context=False)
        ]
        if code == "invalid_manifest":
            for issue in issues:
                issue["loc"] = _manifest_location(issue["loc"], issue["type"])
                if issue["type"] == "extra_forbidden":
                    section = _MANIFEST_SECTIONS.get(issue["loc"])
                    if section:
                        issue["allowed"] = list(section.model_fields)
            payload["validation_errors"] = issues
        details = [
            f"{'.'.join(map(str, issue['loc'])) or 'input'}: {issue['msg']}" for issue in issues
        ]
        payload["error"] = f"{len(details)} validation error(s): " + "; ".join(details)
    else:
        payload["error"] = str(error)
        if isinstance(error, UnsupportedSubmissionOptions):
            payload["validation_errors"] = [
                {
                    "loc": ["metadata", error.key],
                    "type": "enum",
                    "msg": str(error),
                    "allowed": error.allowed,
                }
            ]
    identity = getattr(error, "run_id", None) or run_id
    if identity is not None:
        payload["run_id"] = identity
    server_id = getattr(error, "server_id", None)
    if server_id is not None:
        payload["server_id"] = server_id
    state = getattr(error, "submission_state", None)
    if state is not None:
        payload["submission_state"] = state
    elif operation == "submit":
        state = "unknown" if submission_started else "not_accepted"
        if (
            isinstance(error, (HostSelectionError, SubmissionConflict))
            or code == "unsupported_option"
        ):
            state = "not_accepted"
        payload["submission_state"] = state
    if identity and (
        state == "unknown"
        or (state == "not_accepted" and code in {"worker_unavailable", "storage_quota_exceeded"})
    ):
        payload["recovery_command"] = ["gpuops", "reconcile", identity, "--json"]
    return payload


def print_error(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print_json(payload)
        return
    print(f"gpuops: {payload['error']}", file=sys.stderr)
    for issue in payload.get("validation_errors", []):
        if issue["type"] == "extra_forbidden" and issue.get("allowed"):
            section = ".".join(map(str, issue["loc"])) or "job"
            print(f"Allowed fields for {section}: {', '.join(issue['allowed'])}", file=sys.stderr)
    if payload.get("run_id"):
        print(f"run_id: {payload['run_id']}", file=sys.stderr)
    if payload.get("recovery_command"):
        print(
            f"Recover this submission: {shlex.join(payload['recovery_command'])}", file=sys.stderr
        )
