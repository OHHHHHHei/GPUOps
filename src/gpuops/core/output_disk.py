"""Free space for experiment outputs on the Worker's local filesystems."""

from __future__ import annotations

import errno
import os
import shutil
import stat
from collections.abc import Iterable

from gpuops.models import JobRecord, OutputDiskRequest, OutputDiskStatus

MIB = 1024 * 1024


class OutputDisks:
    """Account for one full additional save per active job on each filesystem."""

    def __init__(self, active: Iterable[JobRecord]) -> None:
        self._devices: dict[str, int] = {}
        self._required: dict[int, int] = {}
        for record in active:
            self.add(record)

    def _device(self, directory: str) -> int:
        if directory not in self._devices:
            info = os.stat(directory)
            if not stat.S_ISDIR(info.st_mode):
                raise NotADirectoryError(errno.ENOTDIR, "not a directory", directory)
            self._devices[directory] = info.st_dev
        return self._devices[directory]

    def add(self, record: JobRecord) -> None:
        disk = record.spec.resources.output_disk
        if disk is None:
            return
        try:
            device = self._device(disk.directory)
        except OSError:
            # An inaccessible output must not block jobs on unrelated volumes.
            return
        self._required[device] = self._required.get(device, 0) + disk.min_free_mib

    def check(self, disk: OutputDiskRequest, *, allocated: bool = False) -> OutputDiskStatus:
        required = disk.min_free_mib
        try:
            device = self._device(disk.directory)
            if not os.access(disk.directory, os.W_OK | os.X_OK):
                raise PermissionError(errno.EACCES, "directory is not writable", disk.directory)
            total = self._required.get(device, 0)
            required = max(total, disk.min_free_mib) if allocated else total + disk.min_free_mib
            free = shutil.disk_usage(disk.directory).free
        except OSError as error:
            return OutputDiskStatus(
                directory=disk.directory,
                min_free_mib=disk.min_free_mib,
                required_mib=required,
                free_bytes=None,
                status="unavailable",
                error=error.strerror or str(error),
            )
        return OutputDiskStatus(
            directory=disk.directory,
            min_free_mib=disk.min_free_mib,
            required_mib=required,
            free_bytes=free,
            status="ready" if free >= required * MIB else "low",
        )


def output_warning(check: OutputDiskStatus) -> str:
    if check.status == "unavailable":
        return f"Output directory {check.directory} is unavailable: {check.error}."
    if check.status == "low" and check.free_bytes is not None:
        return (
            f"Output disk at {check.directory} has {check.free_bytes // MIB} MiB free. "
            f"Jobs on this filesystem need {check.required_mib} MiB free in total."
        )
    return ""
