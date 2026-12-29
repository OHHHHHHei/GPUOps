"""Detached child lifecycle and bounded console capture for job supervision."""

from __future__ import annotations

import errno
import fcntl
import os
import select
import signal
import subprocess
import time
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

from gpuops.file_io import SPACE_ERRORS
from gpuops.worker import process_identity
from gpuops.worker import supervisor_records as records

SPACE_RETRY_SECONDS = 5.0


def run_supervisor(intent_path: Path, lock_fd: int) -> int:
    """Run the detached supervisor process for one persisted launch intent."""

    intent = records.read_optional_json(intent_path)
    if intent is None:
        return 125
    run_directory = intent_path.parent
    receipt_path = run_directory / "receipt.json"
    result_path = run_directory / "result.json"
    launch_token = str(intent["launch_token"])
    run_id = str(intent["run_id"])
    accepted_at = records.utc_now()
    supervisor_identity = process_identity.current_process_identity()
    receipt = records.SupervisorReceipt(
        run_id=run_id,
        launch_token=launch_token,
        status="accepted",
        accepted_at=accepted_at,
        supervisor=supervisor_identity,
    )
    child: subprocess.Popen[bytes] | None = None
    pending_signal: int | None = None

    def forward_signal(signum: int, _frame: Any) -> None:
        nonlocal pending_signal
        pending_signal = signum
        if child is not None and child.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signum)

    signal.signal(signal.SIGTERM, forward_signal)
    signal.signal(signal.SIGINT, forward_signal)

    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records.atomic_write_json(receipt_path, receipt.as_json_dict())
        started_at: str | None = None
        launch_error: str | None = None
        console_incomplete = False
        try:
            environment = os.environ.copy()
            environment.update(intent["environment"])
            child = subprocess.Popen(
                intent["argv"],
                cwd=intent["cwd"],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                shell=False,
                close_fds=True,
                start_new_session=True,
            )
            started_at = records.utc_now()
            # start_new_session guarantees the child's PGID equals its PID,
            # even when a very short command exits before procfs can be read.
            child_identity = process_identity.identity_with_fallback(
                child.pid,
                fallback_pgid=child.pid,
            )
            receipt = records.SupervisorReceipt(
                run_id=run_id,
                launch_token=launch_token,
                status="running",
                accepted_at=accepted_at,
                supervisor=supervisor_identity,
                child=child_identity,
                child_started_at=started_at,
            )
            if pending_signal is not None:
                os.killpg(child.pid, pending_signal)
            if child.stdout is None:
                raise records.SupervisorError("child stdout pipe was not created")
            console_incomplete = _capture_output(
                child.stdout,
                receipt_path,
                receipt,
                Path(intent["console_path"]),
                int(intent["console_max_bytes"]),
                int(intent["console_backups"]),
            )
            exit_code = child.wait()
        except (OSError, ValueError, TypeError, records.SupervisorError) as error:
            launch_error = f"{type(error).__name__}: {error}"
            exit_code = 127
            if child is not None and child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()

        result = records.SupervisorResult(
            run_id=run_id,
            launch_token=launch_token,
            exit_code=exit_code,
            started_at=started_at,
            finished_at=records.utc_now(),
            launch_error=launch_error,
            console_incomplete=console_incomplete,
        )
        _write_final(receipt_path, replace(receipt, status="finished").as_json_dict())
        # The result is the final completion marker. Readers that observe it
        # can rely on the finished receipt and quota release already existing.
        _write_final(result_path, result.as_json_dict(), release=intent.get("reservation_path"))
        return 0
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def _write_final(path: Path, payload: dict[str, Any], *, release: str | None = None) -> None:
    """Keep the run lock and the observed outcome until it can be published."""
    while True:
        try:
            if release:
                Path(release).unlink(missing_ok=True)
            records.atomic_write_json(path, payload)
            return
        except OSError as error:
            if error.errno not in SPACE_ERRORS:
                raise
            time.sleep(SPACE_RETRY_SECONDS)


def _capture_output(
    stream: Any,
    receipt_path: Path,
    receipt: records.SupervisorReceipt,
    path: Path,
    max_bytes: int,
    backups: int,
) -> bool:
    """Return whether disk pressure interrupted logging after the child started."""
    published = incomplete = False
    while True:
        try:
            if not published:
                records.atomic_write_json(receipt_path, receipt.as_json_dict())
                published = True
            pump_console(stream, path, max_bytes, backups)
            return incomplete
        except OSError as error:
            if error.errno not in SPACE_ERRORS:
                raise
            # A failed console write may already have consumed a chunk.
            incomplete |= published

        # Sleeping here would fill stdout and block training. Drain the pipe
        # until the next retry, including when the running receipt failed.
        retry_at = time.monotonic() + SPACE_RETRY_SECONDS
        while (remaining := retry_at - time.monotonic()) > 0:
            if not select.select([stream], [], [], remaining)[0]:
                break
            if not stream.read1(64 * 1024):
                return incomplete
            incomplete = True


def pump_console(stream: Any, path: Path, max_bytes: int, backups: int) -> None:
    """Copy a child pipe promptly into bounded, rotated console files."""

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    handle = path.open("ab", buffering=0)
    read_chunk = getattr(stream, "read1", stream.read)
    try:
        os.chmod(path, 0o600)
        size = path.stat().st_size
        while True:
            # BufferedReader.read(size) waits for the requested size or EOF on
            # a pipe. read1() returns after one underlying read, making small
            # flushed writes visible while the child is still running.
            chunk = read_chunk(64 * 1024)
            if not chunk:
                break
            offset = 0
            while offset < len(chunk):
                if size >= max_bytes:
                    handle.close()
                    _rotate_console(path, backups)
                    handle = path.open("ab", buffering=0)
                    os.chmod(path, 0o600)
                    size = 0
                length = min(max_bytes - size, len(chunk) - offset)
                written = handle.write(chunk[offset : offset + length])
                if not written:
                    raise OSError(errno.ENOSPC, "no space for console output")
                size += written
                offset += written
        handle.flush()
        os.fsync(handle.fileno())
    finally:
        handle.close()


def _rotate_console(path: Path, backups: int) -> None:
    if backups == 0:
        path.unlink(missing_ok=True)
        return
    oldest = path.with_name(f"{path.name}.{backups}")
    oldest.unlink(missing_ok=True)
    for index in range(backups - 1, 0, -1):
        source = path.with_name(f"{path.name}.{index}")
        if source.exists():
            os.replace(source, path.with_name(f"{path.name}.{index + 1}"))
    if path.exists():
        os.replace(path, path.with_name(f"{path.name}.1"))
