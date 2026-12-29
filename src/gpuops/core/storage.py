from __future__ import annotations

import fcntl
import os
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from gpuops.contracts import is_valid_run_id

GIB = 1024**3
DEFAULT_TOTAL_BUDGET_BYTES = GIB
DEFAULT_LOG_BUDGET_BYTES = GIB


class StorageError(RuntimeError):
    pass


class StorageQuotaExceeded(StorageError):
    pass


@dataclass(frozen=True)
class StorageUsage:
    total_bytes: int
    log_bytes: int


@dataclass(frozen=True)
class CleanupReport:
    before: StorageUsage
    after: StorageUsage
    removed_paths: tuple[str, ...]
    reclaimed_bytes: int


class StorageBudget:
    """Budget and cleanup policy for GPUOps-owned state only.

    Cleanup is deliberately limited to ``logs/`` below the state root. Queue
    records and arbitrary experiment outputs are never cleanup candidates.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        total_budget_bytes: int = DEFAULT_TOTAL_BUDGET_BYTES,
        log_budget_bytes: int = DEFAULT_LOG_BUDGET_BYTES,
        high_watermark: float = 0.90,
        target_watermark: float = 0.75,
    ) -> None:
        if total_budget_bytes <= 0 or log_budget_bytes <= 0:
            raise ValueError("storage budgets must be positive")
        if log_budget_bytes > total_budget_bytes:
            raise ValueError("log budget cannot exceed the total storage budget")
        if not 0 < target_watermark < high_watermark <= 1:
            raise ValueError("watermarks must satisfy 0 < target < high <= 1")

        self.root = Path(root)
        self.total_budget_bytes = total_budget_bytes
        self.log_budget_bytes = log_budget_bytes
        self.high_watermark = high_watermark
        self.target_watermark = target_watermark
        self.logs_directory = self.root / "logs"
        self.reservation_directory = self.root / ".log-reservations"
        self.lock_path = self.root / ".storage.lock"

        self._secure_directory(self.root)
        self._secure_directory(self.logs_directory)
        self._secure_directory(self.reservation_directory)
        self.lock_path.touch(mode=0o600, exist_ok=True)
        os.chmod(self.lock_path, 0o600)

    @staticmethod
    def _secure_directory(path: Path) -> None:
        path.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(path, 0o700)

    @contextmanager
    def _lock(self) -> Iterator[None]:
        with self.lock_path.open("r+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def usage(self) -> StorageUsage:
        with self._lock():
            return self._usage_unlocked()

    def prepare_log_file(self, relative_path: str | Path) -> Path:
        """Create a private GPUOps log file and return its absolute path."""

        target = self._safe_log_path(relative_path)
        with self._lock():
            current = self._cleanup_unlocked(0, 0, set()).after
            if current.total_bytes > self.total_budget_bytes:
                raise StorageQuotaExceeded("GPUOps storage is already over its hard limit")
            target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            parent = target.parent
            while True:
                os.chmod(parent, 0o700)
                if parent == self.logs_directory:
                    break
                parent = parent.parent
            target.touch(mode=0o600, exist_ok=True)
            os.chmod(target, 0o600)
        return target

    def cleanup_high_watermark(
        self,
        *,
        additional_bytes: int = 0,
        additional_log_bytes: int = 0,
        protected_paths: Iterable[str | Path] = (),
    ) -> CleanupReport:
        self._validate_additional(additional_bytes, additional_log_bytes)
        protected = {self._resolved(path) for path in protected_paths}
        with self._lock():
            return self._cleanup_unlocked(additional_bytes, additional_log_bytes, protected)

    def reserve_log_capacity(self, key: str, size_bytes: int) -> Path:
        """Atomically reserve the maximum bytes a live log may consume."""

        if not is_valid_run_id(key):
            raise ValueError("invalid log reservation key")
        if size_bytes <= 0:
            raise ValueError("log reservation size must be positive")
        path = self.reservation_directory / f"{key}.reserve"
        with self._lock():
            if path.exists():
                if path.stat().st_size != size_bytes:
                    raise StorageError("log reservation already exists with a different size")
                return path
            self._ensure_capacity_unlocked(size_bytes, size_bytes, set())
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.fchmod(descriptor, 0o600)
                os.ftruncate(descriptor, size_bytes)
                os.fsync(descriptor)
            except OSError:
                # A partial reservation would prevent the next launch retry.
                path.unlink(missing_ok=True)
                raise
            finally:
                os.close(descriptor)
            return path

    def release_log_capacity(self, key: str) -> None:
        if not is_valid_run_id(key):
            raise ValueError("invalid log reservation key")
        with self._lock():
            (self.reservation_directory / f"{key}.reserve").unlink(missing_ok=True)

    def ensure_capacity(
        self,
        *,
        additional_bytes: int = 0,
        additional_log_bytes: int = 0,
        protected_paths: Iterable[str | Path] = (),
    ) -> CleanupReport:
        """Clean at high water and reject writes that exceed a hard budget."""

        self._validate_additional(additional_bytes, additional_log_bytes)
        protected = {self._resolved(path) for path in protected_paths}
        with self._lock():
            return self._ensure_capacity_unlocked(additional_bytes, additional_log_bytes, protected)

    def _ensure_capacity_unlocked(
        self, additional_bytes: int, additional_log_bytes: int, protected: set[Path]
    ) -> CleanupReport:
        report = self._cleanup_unlocked(additional_bytes, additional_log_bytes, protected)
        if report.after.total_bytes + additional_bytes > self.total_budget_bytes:
            raise StorageQuotaExceeded(
                f"GPUOps storage would exceed {self.total_budget_bytes} bytes"
            )
        if report.after.log_bytes + additional_log_bytes > self.log_budget_bytes:
            raise StorageQuotaExceeded(f"GPUOps logs would exceed {self.log_budget_bytes} bytes")
        return report

    @contextmanager
    def queue_write(self, record_bytes: int) -> Iterator[Callable[[int], None]]:
        """Share one usage scan between a required record and its optional index update."""
        with self._lock():
            usage = self._ensure_capacity_unlocked(record_bytes, 0, set()).after
            remaining = int(self.total_budget_bytes * self.high_watermark) - usage.total_bytes

            def ensure_index_capacity(growth: int) -> None:
                # Counting the full replacement overestimates net growth. Near the
                # watermark, check actual usage after the record has been replaced.
                if record_bytes + growth > remaining:
                    self._ensure_capacity_unlocked(growth, 0, set())

            yield ensure_index_capacity

    def _cleanup_unlocked(
        self,
        additional_bytes: int,
        additional_log_bytes: int,
        protected: set[Path],
    ) -> CleanupReport:
        before = self._usage_unlocked()
        log_high = int(self.log_budget_bytes * self.high_watermark)
        total_high = int(self.total_budget_bytes * self.high_watermark)
        if (
            before.log_bytes + additional_log_bytes <= log_high
            and before.total_bytes + additional_bytes <= total_high
        ):
            # The common case: one scan, nothing to remove.
            return CleanupReport(before=before, after=before, removed_paths=(), reclaimed_bytes=0)
        removed: list[str] = []
        protected = protected.union(self._active_log_paths_unlocked())

        current = before
        if before.log_bytes + additional_log_bytes > log_high:
            log_target = max(
                0,
                int(self.log_budget_bytes * self.target_watermark) - additional_log_bytes,
            )
            self._remove_oldest_until(log_target, protected, removed)
            current = self._usage_unlocked()
        if current.total_bytes + additional_bytes > total_high:
            total_target = max(
                0,
                int(self.total_budget_bytes * self.target_watermark) - additional_bytes,
            )
            self._remove_oldest_until(
                total_target, protected, removed, total_bytes=current.total_bytes
            )
            current = self._usage_unlocked()

        self._remove_empty_directories(self.logs_directory)
        return CleanupReport(
            before=before,
            after=current,
            removed_paths=tuple(removed),
            reclaimed_bytes=max(0, before.total_bytes - current.total_bytes),
        )

    def _remove_oldest_until(
        self,
        target_bytes: int,
        protected: set[Path],
        removed: list[str],
        *,
        total_bytes: int | None = None,
    ) -> None:
        log_bytes = 0
        ordered = []
        for entry in self._regular_files(self.logs_directory):
            with suppress(FileNotFoundError):
                info = entry.stat(follow_symlinks=False)
                log_bytes += info.st_size
                path = Path(entry.path)
                if self._resolved(path) not in protected:
                    ordered.append((info.st_mtime_ns, path, info.st_size))
        # The log-only target applies to files on disk, excluding reservations.
        current_size = log_bytes if total_bytes is None else total_bytes
        for _, path, size in sorted(ordered):
            if current_size <= target_bytes:
                break
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            current_size -= size
            removed.append(str(path.relative_to(self.root)))

    def _usage_unlocked(self) -> StorageUsage:
        # Every queue write runs this scan while holding the queue lock.
        total = logs = 0
        log_prefixes = (
            os.path.join(self.logs_directory, ""),
            os.path.join(self.reservation_directory, ""),
        )
        for entry in self._regular_files(self.root):
            try:
                size = entry.stat(follow_symlinks=False).st_size
            except FileNotFoundError:
                # Atomic state updates can remove a temporary file after enumeration.
                continue
            total += size
            if entry.path.startswith(log_prefixes):
                logs += size
        return StorageUsage(total_bytes=total, log_bytes=logs)

    def _active_log_paths_unlocked(self) -> set[Path]:
        protected: set[Path] = set()
        for reservation in self.reservation_directory.glob("*.reserve"):
            run_id = reservation.name.removesuffix(".reserve")
            run_logs = self.logs_directory / run_id
            protected.update(self._resolved(entry.path) for entry in self._regular_files(run_logs))
        return protected

    @staticmethod
    def _regular_files(directory: Path) -> Iterator[os.DirEntry[str]]:
        """Walk regular files below a directory without following links inside it."""

        pending = [os.fspath(directory)]
        while pending:
            try:
                with os.scandir(pending.pop()) as entries:
                    children = list(entries)
            except OSError:
                continue
            for entry in children:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    yield entry

    @staticmethod
    def _remove_empty_directories(root: Path) -> None:
        directories = [path for path in root.rglob("*") if path.is_dir() and not path.is_symlink()]
        for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
            with suppress(OSError):
                directory.rmdir()

    def _safe_log_path(self, relative_path: str | Path) -> Path:
        relative = Path(relative_path)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise ValueError("log path must be a relative path within the GPUOps log directory")
        target = self._resolved(self.logs_directory / relative)
        if (
            target == self._resolved(self.logs_directory)
            or self._resolved(self.logs_directory) not in target.parents
        ):
            raise ValueError("log path escapes the GPUOps log directory")
        return target

    @staticmethod
    def _resolved(path: str | Path) -> Path:
        return Path(path).expanduser().resolve(strict=False)

    @staticmethod
    def _validate_additional(additional_bytes: int, additional_log_bytes: int) -> None:
        if additional_bytes < 0 or additional_log_bytes < 0:
            raise ValueError("additional byte counts cannot be negative")
        if additional_log_bytes > additional_bytes:
            raise ValueError("additional log bytes cannot exceed additional total bytes")
