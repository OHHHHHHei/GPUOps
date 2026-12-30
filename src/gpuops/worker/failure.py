"""Conservative failure hints. Never forward console text or exception arguments."""

from __future__ import annotations

import re
from typing import NamedTuple

from gpuops.models import JobRecord
from gpuops.progress import ANSI
from gpuops.worker.console import valid_report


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
    if record.console_incomplete or not tail:
        return _UNKNOWN
    if record.exit_code is not None and (record.exit_code < 0 or record.exit_code in (137, 143)):
        return _UNKNOWN

    in_traceback = False
    hint = _UNKNOWN
    flushed: set[str] = set()
    for raw in tail[-65536:].splitlines():
        line = _RANK.sub("", ANSI.sub("", raw.decode("utf-8", errors="replace"))).rstrip()
        if not line:
            continue
        if line == "Traceback (most recent call last):":
            in_traceback = True
            hint = _UNKNOWN
            flushed.clear()
        elif (
            hint != _UNKNOWN
            and record.launch
            and record.finished_at
            and valid_report(
                raw, record.launch.started_at.timestamp(), record.finished_at.timestamp()
            )
            and (kind := line.partition(" ")[0]) not in flushed
        ):
            # One final progress and compute pair can flush after an exception.
            # Further reports mean the program may have recovered.
            flushed.add(kind)
        elif not line[0].isspace():
            hint = _exception(line) if in_traceback else _UNKNOWN
            if in_traceback and hint == _UNKNOWN:
                hint = _PYTHON_ERRORS.get(line.partition(":")[0], _UNKNOWN)
            in_traceback = False
    return hint
