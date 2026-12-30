"""Copyable, standard-library-only checkpoint saving that waits out a full disk."""

from __future__ import annotations

import contextlib
import errno
import io
import os
import shutil
import sys
import time
import uuid
from collections.abc import Callable
from typing import Any, BinaryIO

_SPACE_ERRORS = (errno.ENOSPC, errno.EDQUOT)
_NO_DIRECTORY_SYNC = (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP)


def save_checkpoint(
    path: str | os.PathLike[str],
    write: Callable[[Any], object],
    *,
    timeout: float | None = None,
    retry_seconds: float = 30.0,
) -> None:
    """Replace ``path`` with what ``write(file)`` produces, waiting while the disk is full.

    ``write`` may run several times, so it must produce the same checkpoint each
    time, for example ``lambda file: torch.save(state, file)``. The previous
    checkpoint stays in place until the new one is complete. ``timeout`` limits
    the wait in seconds; when it ends, the disk-full ``OSError`` is raised.
    Every other error is raised immediately.
    """

    if retry_seconds <= 0:
        raise ValueError("retry_seconds must be positive")
    target = os.path.realpath(path)
    deadline = None if timeout is None else time.monotonic() + timeout
    waited = False
    while True:
        error, size = _attempt(target, write)
        if error is None:
            if waited:
                _log(f"Checkpoint saved after waiting for space: {target}")
            return
        waited = True
        while True:
            pause = retry_seconds
            if deadline is not None:
                pause = min(pause, deadline - time.monotonic())
                if pause <= 0:
                    raise error
            time.sleep(pause)
            if deadline is not None and time.monotonic() >= deadline:
                raise error
            if _may_fit(target, error, size):
                break


def try_save_checkpoint(path: str | os.PathLike[str], write: Callable[[Any], object]) -> bool:
    """Make one attempt. Return ``False`` if the disk is full; raise any other error."""

    error, _ = _attempt(os.path.realpath(path), write)
    return error is None


class _CheckpointFile(io.BufferedIOBase):
    """Write-only stream that remembers a failed write instead of raising it.

    Serializers can hide the original error: PyTorch may turn it into a
    RuntimeError. After a failure the remaining data is only counted, so the
    serializer finishes normally and the full checkpoint size is known. There is
    no ``fileno``, so libraries cannot write around this object.
    """

    def __init__(self, handle: BinaryIO) -> None:
        self._handle = handle
        self.error: OSError | None = None
        self.size = 0

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        count = memoryview(data).nbytes
        self.size += count
        if self.error is None:
            try:
                self._handle.write(data)
            except OSError as error:
                self.error = error
        return count


def _attempt(target: str, write: Callable[[Any], object]) -> tuple[OSError | None, int]:
    """Return the disk-full error, if any, and the checkpoint size seen so far."""

    directory, name = os.path.split(target)
    temporary = os.path.join(directory, f".{name}.{uuid.uuid4().hex}.tmp")
    size = 0
    in_callback = False
    try:
        # Unbuffered, so a failed write cannot be retried when the file is closed.
        with open(temporary, "xb", buffering=0) as raw:
            handle = io.BufferedWriter(raw, 1024 * 1024)
            stream = _CheckpointFile(handle)
            try:
                in_callback = True
                write(stream)
                in_callback = False
                size = stream.size
                if stream.error is not None:
                    raise stream.error
                handle.flush()
                os.fsync(raw.fileno())
            finally:
                raw.close()
        if os.path.exists(target):
            shutil.copymode(target, temporary)
        os.replace(temporary, target)
    except OSError as error:
        # An error raised by the callback itself is not about this file.
        if in_callback or error.errno not in _SPACE_ERRORS:
            raise
        _report(target, error, size)
        return error, size
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

    # The new file is already visible. Never serialize it a second time just
    # because persistence of the directory entry could not be confirmed.
    try:
        _sync_directory(directory)
    except OSError as error:
        if error.errno not in _SPACE_ERRORS:
            raise
        _log(
            f"Checkpoint saved at {target}. Directory sync failed ({error.strerror}). "
            "A system crash could lose the rename."
        )
    return None, size


def _may_fit(target: str, error: OSError, size: int) -> bool:
    """Skip attempts that would only fill the disk again."""

    if error.errno != errno.ENOSPC:
        return True  # A quota does not show up in the filesystem's free space.
    try:
        return shutil.disk_usage(os.path.dirname(target)).free >= size
    except OSError:
        return True


def _sync_directory(directory: str) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    except OSError as error:
        if error.errno not in _NO_DIRECTORY_SYNC:
            raise
    finally:
        os.close(descriptor)


def _report(target: str, error: OSError, size: int) -> None:
    needed = f". The checkpoint needs {size / 1024**2:.1f} MiB" if size >= 1024**2 else ""
    # GPUOps recognizes this prefix when it describes a waiting job.
    _log(f"Checkpoint not saved: {error.strerror}: {target}{needed}")


def _log(message: str) -> None:
    with contextlib.suppress(OSError):  # The log can be on the same full disk.
        print(message, file=sys.stderr, flush=True)


def demo() -> None:
    """Save a small checkpoint twice without a GPU or a training framework."""

    import json
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "latest.json")
        for step in (1, 2):
            state = json.dumps({"step": step}).encode()

            def write(file: BinaryIO, state: bytes = state) -> None:
                file.write(state)

            save_checkpoint(path, write, timeout=60)
        with open(path, encoding="utf-8") as handle:
            print(handle.read())


if __name__ == "__main__":
    demo()
