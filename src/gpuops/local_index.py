"""Disposable indexes over directories whose records are atomically replaced."""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import TypeVar

from gpuops.file_io import DirectorySignature, atomic_write_bytes
from gpuops.models import StrictModel

_Index = TypeVar("_Index", bound="LocalIndex")
IDLE_INDEX = ".gpuops-idle.json"


def invalidate_idle_index(directory: Path) -> None:
    # A tmpfs directory timestamp can stay unchanged across atomic replacements.
    # Drop the idle marker under the store lock before publishing a record.
    (directory.parent / IDLE_INDEX).unlink(missing_ok=True)


class LocalIndex(StrictModel):
    directories: tuple[str, ...] = ()

    @classmethod
    def load(cls: type[_Index], path: Path, *directories: Path) -> _Index | None:
        try:
            index = cls.model_validate_json(path.read_bytes())
            if index.directories == tuple(DirectorySignature.read(d).encode() for d in directories):
                return index
        except (OSError, ValueError):
            pass
        return None

    def save(self, path: Path, *directories: Path) -> None:
        # Writers hold the store lock. A missed cache write only costs a rescan.
        with suppress(OSError):
            self.directories = tuple(DirectorySignature.read(d).encode() for d in directories)
            atomic_write_bytes(path, self.model_dump_json().encode(), durable=False)
