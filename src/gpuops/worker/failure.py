"""Conservative failure hints. Never forward console text or exception arguments."""

from __future__ import annotations

import re
from typing import NamedTuple

from gpuops.models import JobRecord
from gpuops.progress import ANSI
from gpuops.worker.console import filter_reports


class FailureHint(NamedTuple):
    category: str
    evidence: str
    next_action: str


_UNKNOWN = FailureHint("unknown", "inconclusive", "inspect_logs")
# Retain the exception class even when its arguments cannot establish a cause.
_PYTHON_ERRORS = {
    name: FailureHint("python_exception", name, "inspect_logs")
    for name in (
        "AssertionError",
        "AttributeError",
        "ImportError",
        "IndexError",
        "KeyError",
        "MemoryError",
        "NameError",
        "RuntimeError",
        "TypeError",
        "UnboundLocalError",
        "ValueError",
        "ZeroDivisionError",
    )
}
_ERRNOS = {
    "2": FailureHint("file_not_found", "ENOENT", "check_file_paths"),
    "13": FailureHint("permission_denied", "EACCES", "check_permissions"),
    "28": FailureHint("disk_full", "ENOSPC", "check_disk_space"),
    "122": FailureHint("quota_exceeded", "EDQUOT", "check_quota"),
}
_OOM = FailureHint("cuda_out_of_memory", "cuda_oom_exception", "review_gpu_memory")
_RANK = re.compile(r"^\[rank\d+\]: ?")
_OS_ERROR = re.compile(r"^(?:OSError|FileNotFoundError|PermissionError): \[Errno (\d+)\]")


def _exception(line: str) -> FailureHint:
    if match := _OS_ERROR.match(line):
        return _ERRNOS.get(match[1], _UNKNOWN)
    if line.startswith("FileNotFoundError:"):
        return FailureHint("file_not_found", "FileNotFoundError", "check_file_paths")
    if line.startswith("PermissionError:"):
        return FailureHint("permission_denied", "PermissionError", "check_permissions")
    if line.startswith("ModuleNotFoundError:"):
        return FailureHint("module_not_found", "ModuleNotFoundError", "check_environment")
    if line.startswith(
        (
            "torch.cuda.OutOfMemoryError:",
            "torch.OutOfMemoryError: CUDA out of memory",
            "RuntimeError: CUDA out of memory",
            "RuntimeError: CUDA error: out of memory",
        )
    ):
        return _OOM
    return _UNKNOWN


def failure_hint(record: JobRecord, tail: bytes) -> FailureHint:
    """Prefer supervisor evidence, then a final traceback from this launch."""
    if record.launch_error:
        hint = _exception(record.launch_error)
        if hint != _UNKNOWN:
            return hint
        return FailureHint("launch_failed", "launch_error", "inspect_logs")
    if record.failure_reason == "supervisor exited without a durable result":
        return FailureHint("supervisor_lost", "missing_result", "inspect_logs")
    if record.failure_reason and record.failure_reason.startswith("launch failed:"):
        return FailureHint("launch_failed", "launch_error", "inspect_logs")
    if record.console_incomplete or not tail or record.exit_code in (-9, 137):
        return _UNKNOWN

    # Ignore earlier handled exceptions, mentions in user output and distributed
    # shutdown noise. A wrapper traceback alone does not establish a root cause.
    # A reporter may flush one final sample after the traceback. Keep ordinary
    # retry messages and malformed records as evidence against a final error.
    content = tail[-65536:]
    if record.launch and record.finished_at:
        content, _ = filter_reports(
            content,
            truncated=len(content) == 65536,
            started_at=record.launch.started_at.timestamp(),
            now=record.finished_at.timestamp(),
        )
    lines = ANSI.sub("", content.decode("utf-8", errors="replace")).splitlines()
    in_traceback = False
    hint = _UNKNOWN
    for raw in lines:
        line = _RANK.sub("", raw).rstrip()
        if not line:
            continue
        if line == "Traceback (most recent call last):":
            in_traceback = True
            hint = _UNKNOWN
        elif not line[0].isspace():
            hint = _exception(line) if in_traceback else _UNKNOWN
            if in_traceback and hint == _UNKNOWN:
                hint = _PYTHON_ERRORS.get(line.partition(":")[0], _UNKNOWN)
            in_traceback = False
    return hint
