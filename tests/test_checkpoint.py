from __future__ import annotations

import errno
import io
import os
import runpy
import stat
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/checkpoint.example.py"
MODULE = runpy.run_path(str(EXAMPLE))
save_checkpoint = MODULE["save_checkpoint"]
try_save_checkpoint = MODULE["try_save_checkpoint"]
# Patching the live function globals; runpy returns a copy of the namespace.
GLOBALS = save_checkpoint.__globals__

Usage = namedtuple("Usage", "total used free")


class Disk:
    """Fail chosen file operations and count the waits between attempts."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.write_error: int | None = None
        self.write_limit = 0
        self.free = 0
        self.sleeps: list[float] = []
        self.now = 0.0
        self.on_sleep: Any = lambda: None
        disk = self

        class Writer(io.BufferedWriter):
            written = 0

            def write(self, data: Any) -> int:
                self.written += len(data)
                if disk.write_error is not None and self.written > disk.write_limit:
                    raise OSError(disk.write_error, os.strerror(disk.write_error))
                return super().write(data)

        fake_io = type(
            "FakeIO", (), {"BufferedWriter": Writer, "BufferedIOBase": io.BufferedIOBase}
        )
        fake_time = type(
            "FakeTime", (), {"sleep": staticmethod(self._sleep), "monotonic": lambda: disk.now}
        )
        fake_shutil = type(
            "FakeShutil",
            (),
            {
                "disk_usage": staticmethod(lambda _: Usage(0, 0, disk.free)),
                "copymode": staticmethod(GLOBALS["shutil"].copymode),
            },
        )
        monkeypatch.setitem(GLOBALS, "io", fake_io)
        monkeypatch.setitem(GLOBALS, "time", fake_time)
        monkeypatch.setitem(GLOBALS, "shutil", fake_shutil)

    def _sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        self.on_sleep()


@pytest.fixture
def disk(monkeypatch: pytest.MonkeyPatch) -> Disk:
    return Disk(monkeypatch)


@pytest.fixture
def target(tmp_path: Path) -> Path:
    path = tmp_path / "latest.pt"
    path.write_bytes(b"old")
    return path


def only_target(target: Path) -> bool:
    return list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EDQUOT])
def test_waits_and_retries_after_a_partial_write(
    disk: Disk, target: Path, code: int, capfd: pytest.CaptureFixture[str]
) -> None:
    disk.write_error, disk.write_limit = code, 4
    seen: list[tuple[bytes, bool]] = []

    def free_space() -> None:
        seen.append((target.read_bytes(), only_target(target)))
        if len(disk.sleeps) == 2:
            disk.write_error, disk.free = None, 8

    disk.on_sleep = free_space
    calls = []

    def write(file: Any) -> None:
        calls.append(1)
        file.write(b"new1")
        file.write(b"new2")

    save_checkpoint(target, write, retry_seconds=5)

    assert target.read_bytes() == b"new1new2"
    assert seen == [(b"old", True), (b"old", True)]
    assert disk.sleeps == [5, 5]
    # Too little free space skips an attempt; a quota cannot be checked in advance.
    assert len(calls) == (2 if code == errno.ENOSPC else 3)
    assert only_target(target)
    lines = capfd.readouterr().err.splitlines()
    # GPUOps reads the last log line to tell a waiting job from a quiet one.
    assert all(line.startswith("Checkpoint not saved: ") for line in lines[:-1])
    assert lines[-1] == f"Checkpoint saved after waiting for space: {target}"


def test_serializer_does_not_see_the_failure(disk: Disk, target: Path) -> None:
    disk.write_error = errno.ENOSPC
    finished = []

    def write(file: Any) -> None:
        assert file.write(b"header") == 6
        assert file.write(memoryview(b"body")) == 4
        finished.append(True)

    assert try_save_checkpoint(target, write) is False
    assert finished == [True]
    assert target.read_bytes() == b"old"
    assert only_target(target)


def test_timeout_raises_the_disk_error(disk: Disk, target: Path) -> None:
    disk.write_error = errno.ENOSPC
    with pytest.raises(OSError) as caught:
        save_checkpoint(target, lambda file: file.write(b"new"), timeout=12, retry_seconds=5)
    assert caught.value.errno == errno.ENOSPC
    assert disk.sleeps == [5, 5, 2]
    assert target.read_bytes() == b"old"
    assert only_target(target)


def test_timeout_does_not_start_another_write_at_the_deadline(disk: Disk, target: Path) -> None:
    disk.write_error = errno.EDQUOT
    disk.on_sleep = lambda: setattr(disk, "write_error", None)
    with pytest.raises(OSError) as caught:
        save_checkpoint(target, lambda file: file.write(b"new"), timeout=7)
    assert caught.value.errno == errno.EDQUOT
    assert disk.sleeps == [7] and target.read_bytes() == b"old"


def test_directory_sync_after_rename_does_not_repeat_a_published_save(
    disk: Disk, target: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def full_directory(directory: str) -> None:
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setitem(GLOBALS, "_sync_directory", full_directory)
    save_checkpoint(target, lambda file: file.write(b"new"), timeout=1)
    assert target.read_bytes() == b"new" and only_target(target)
    assert disk.sleeps == []
    assert "Directory sync failed" in capsys.readouterr().err


def test_interrupting_the_wait_keeps_the_old_checkpoint(disk: Disk, target: Path) -> None:
    disk.write_error = errno.ENOSPC

    def interrupt() -> None:
        raise KeyboardInterrupt

    disk.on_sleep = interrupt
    with pytest.raises(KeyboardInterrupt):
        save_checkpoint(target, lambda file: file.write(b"new"))
    assert target.read_bytes() == b"old"
    assert only_target(target)


def test_other_write_errors_are_raised(disk: Disk, target: Path) -> None:
    disk.write_error = errno.EIO
    with pytest.raises(OSError) as caught:
        save_checkpoint(target, lambda file: file.write(b"new"))
    assert caught.value.errno == errno.EIO
    assert disk.sleeps == []
    assert target.read_bytes() == b"old"
    assert only_target(target)


@pytest.mark.parametrize(
    "error",
    [RuntimeError("bad state"), KeyboardInterrupt(), OSError(errno.ENOSPC, "another disk")],
)
def test_callback_errors_are_raised(disk: Disk, target: Path, error: BaseException) -> None:
    def write(file: Any) -> None:
        file.write(b"part")
        raise error

    with pytest.raises(type(error)) as caught:
        save_checkpoint(target, write)
    assert caught.value is error
    assert disk.sleeps == []
    assert target.read_bytes() == b"old"
    assert only_target(target)


@pytest.mark.parametrize("operation", ["fsync", "replace"])
def test_late_disk_full_errors_are_retried(
    disk: Disk, target: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    disk.free = 100
    original = getattr(os, operation)
    failures = [OSError(errno.ENOSPC, "full")]

    def fail_once(*args: Any) -> Any:
        if failures:
            raise failures.pop()
        return original(*args)

    monkeypatch.setattr(os, operation, fail_once)
    disk.on_sleep = lambda: seen.append(target.read_bytes())
    seen: list[bytes] = []
    save_checkpoint(target, lambda file: file.write(b"new"))
    assert seen == [b"old"]
    assert target.read_bytes() == b"new"
    assert only_target(target)


def test_unwritable_log_does_not_stop_the_wait(
    disk: Disk, target: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full_log(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setitem(GLOBALS, "print", full_log)
    disk.write_error = errno.ENOSPC
    assert try_save_checkpoint(target, lambda file: file.write(b"new")) is False


def test_keeps_mode_and_symlink(target: Path) -> None:
    target.chmod(0o640)
    link = target.parent / "link.pt"
    link.symlink_to(target.name)
    save_checkpoint(link, lambda file: file.write(b"new"))
    assert link.is_symlink()
    assert target.read_bytes() == b"new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


def test_new_checkpoint_uses_the_umask(tmp_path: Path) -> None:
    previous = os.umask(0o027)
    try:
        save_checkpoint(tmp_path / "first.pt", lambda file: file.write(b"new"))
    finally:
        os.umask(previous)
    assert stat.S_IMODE((tmp_path / "first.pt").stat().st_mode) == 0o640


def test_rejects_a_busy_retry_interval(target: Path) -> None:
    with pytest.raises(ValueError, match="retry_seconds"):
        save_checkpoint(target, lambda file: file.write(b"new"), retry_seconds=0)


@pytest.mark.parametrize("zip_format", [True, False])
def test_pytorch_checkpoint_survives_a_full_disk(
    disk: Disk, target: Path, zip_format: bool
) -> None:
    torch = pytest.importorskip("torch")

    def write(step: int) -> Any:
        state = {"step": step, "weights": torch.full((300_000,), float(step))}
        return lambda file: torch.save(state, file, _use_new_zipfile_serialization=zip_format)

    save_checkpoint(target, write(1))
    disk.write_error, disk.write_limit = errno.ENOSPC, 600_000
    during: list[int] = []

    def free_space() -> None:
        during.append(torch.load(target)["step"])
        disk.write_error, disk.free = None, 10_000_000

    disk.on_sleep = free_space
    save_checkpoint(target, write(2))

    loaded = torch.load(target)
    assert during == [1]
    assert loaded["step"] == 2
    assert torch.equal(loaded["weights"], torch.full((300_000,), 2.0))
    assert only_target(target)
