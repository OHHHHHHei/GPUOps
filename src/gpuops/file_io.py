"""Durable replacement of local state files."""

from __future__ import annotations

import errno
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

SPACE_ERRORS = (errno.ENOSPC, errno.EDQUOT)
LOW_DISK_BYTES = 512 * 1024 * 1024


def atomic_write_bytes(
    path: Path, payload: bytes, *, prefix: str | None = None, durable: bool = True
) -> None:
    """Replace a file with private bytes in an existing directory.

    ``durable=False`` skips both fsyncs for short-lived status files that are
    rewritten every few seconds; the replacement is still atomic.
    """

    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}." if prefix is None else prefix,
        suffix=".tmp",
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
        os.chmod(temporary_name, 0o600)
        os.replace(temporary_name, path)
        if durable:
            fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class DirectorySignature:
    device: int
    inode: int
    size: int
    modified_ns: int

    @classmethod
    def read(cls, directory: Path) -> DirectorySignature:
        metadata = directory.stat()
        return cls(
            device=metadata.st_dev,
            inode=metadata.st_ino,
            size=metadata.st_size,
            modified_ns=metadata.st_mtime_ns,
        )

    def encode(self) -> str:
        return json.dumps(
            [self.device, self.inode, self.size, self.modified_ns],
            separators=(",", ":"),
        )
