"""Read bounded tails of the rotated job console and optionally hide valid reports."""

from __future__ import annotations

import os
import re
from pathlib import Path

from gpuops import compute, progress


def read_console(
    logs_directory: Path, run_id: str, tail_bytes: int
) -> tuple[bytes, list[str], float | None, bool]:
    """Read the end of the rotated console files, naming the newest file first."""

    run_directory = logs_directory / run_id
    expected_directory = run_directory.resolve(strict=False)
    if logs_directory.resolve() not in expected_directory.parents:
        raise ValueError("run_id escapes the log directory")
    if run_directory.is_symlink() or not run_directory.is_dir():
        raise FileNotFoundError(f"no console log exists for {run_id!r}")

    candidates = []
    # Rotation numbers define the stream order even when several files
    # were written within the same filesystem clock tick.
    for path in run_directory.glob("console.log*"):
        match = re.fullmatch(r"console\.log(?:\.([1-9][0-9]*))?", path.name)
        if not match or path.is_symlink() or not path.is_file():
            continue
        try:
            if path.resolve().parent != expected_directory:
                continue
            metadata = path.stat()
        except FileNotFoundError:
            continue
        candidates.append((int(match[1] or 0), path.name, path, metadata.st_size))
    candidates.sort()
    if not candidates:
        raise FileNotFoundError(f"no console log exists for {run_id!r}")

    remaining = tail_bytes
    chunks: list[bytes] = []
    selected_names: list[str] = []
    modified_at: float | None = None
    total_bytes = sum(item[3] for item in candidates)
    for _, name, path, size in candidates:
        if remaining == 0:
            break
        try:
            with path.open("rb") as handle:
                modified = os.fstat(handle.fileno()).st_mtime
                read_bytes = min(size, remaining)
                handle.seek(-read_bytes, os.SEEK_END)
                chunk = handle.read(read_bytes)
                if chunk:
                    modified_at = (
                        max(modified_at, modified) if modified_at is not None else modified
                    )
                    chunks.append(chunk)
                    selected_names.append(name)
                    remaining -= len(chunk)
        except FileNotFoundError:
            continue
    content = b"".join(reversed(chunks))
    if not content and total_bytes:
        raise FileNotFoundError(f"console logs for {run_id!r} changed while being read")
    return content, selected_names, modified_at, total_bytes > len(content)


def _valid_report(raw: bytes, started_at: float, now: float) -> bool:
    try:
        line = progress.ANSI.sub("", raw.decode("utf-8"))
    except UnicodeDecodeError:
        return False
    if step := progress.parse_record(line):
        return started_at - 2 <= step.timestamp <= now + 5
    record = compute.parse_record(line)
    return record is not None and compute.record_issue(record, started_at, now) is None


def filter_reports(
    content: bytes, *, truncated: bool, started_at: float, now: float
) -> tuple[bytes, int]:
    """Preserve console bytes verbatim except for complete, valid reports."""
    if b"GPUOPS_" not in content:
        return content, 0
    lines = content.splitlines(keepends=True)
    kept: list[bytes] = []
    hidden = 0
    for index, raw in enumerate(lines):
        # A cut line may have been an ordinary message quoting a report.
        if (index or not truncated) and b"GPUOPS_" in raw and _valid_report(raw, started_at, now):
            hidden += 1
            # The supplied emitters start with a newline to close open progress bars.
            if index and lines[index - 1] in (b"\n", b"\r\n"):
                kept.pop()
        else:
            kept.append(raw)
    return b"".join(kept), hidden
