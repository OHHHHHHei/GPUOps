"""Recovery of retained reports only, with a temporary Worker state and no GPU."""

import json
from datetime import timedelta
from types import SimpleNamespace

from test_compute import NOW, Host, line

from gpuops.models import JobStatus
from gpuops.worker import metrics
from gpuops.worker.app import build_worker_runtime
from gpuops.worker.runtime import ProcessIdentity
from gpuops.worker.service import WorkerTickResult


def test_worker_recovers_rotated_history_before_console_cleanup(tmp_path):
    host = Host(tmp_path)
    rpc = host.rpc
    host.details(line())
    logs = rpc.logs_directory / "run"
    (logs / "console.log.1").write_text("previous output\n")
    rpc.queue.transition("run", JobStatus.FAILED, now=NOW, exit_code=1)
    runtime = build_worker_runtime(server_id="gpu01", state_directory=tmp_path)
    runtime.identity_reader = lambda pid: ProcessIdentity(pid, 1, "test")
    runtime.sampler_factory = runtime.notifier_factory = None
    runtime.tick = WorkerTickResult
    runtime.run_foreground(max_iterations=1, install_signal_handlers=False)
    for file in logs.iterdir():
        file.unlink()
    reported = rpc.watch({"run_ids": ["run"], "metrics": True})
    compute = reported["observations"]["run"]["metrics"]["compute"]
    assert compute["possibly_incomplete"]
    assert compute["phases"][0]["flops"] == 7.1e16
    assert compute["mfu_percent"] == 50


def history(rpc, name, *, age=0, server="gpu01", logs=True):
    """Seed terminal jobs directly as archived queue records, including tied timestamps."""
    record = rpc.queue.get("run").model_copy(
        update={
            "run_id": name,
            "status": JobStatus.SUCCEEDED,
            "finished_at": NOW - timedelta(seconds=age),
        }
    )
    record.allocation.server_id = server
    (rpc.queue.jobs_directory / f"{name}.json").write_text(record.model_dump_json())
    if logs:
        directory = rpc.logs_directory / name
        directory.mkdir()
        (directory / "console.log").write_text(line(ago=age))
    return rpc.runs_directory / name / "metrics.json"


def scan(rpc):
    return metrics.backfill_reports(
        rpc.queue, "gpu01", rpc.runs_directory, rpc.logs_directory, dict
    )


def test_backfill_pages_newest_first_and_restart_skips_saved_or_removed_logs(tmp_path, monkeypatch):
    rpc = Host(tmp_path).rpc
    oldest = history(rpc, "oldest", age=300)
    tied = [history(rpc, name) for name in ("a", "b", "c")]
    removed = history(rpc, "removed", age=150, logs=False)
    foreign = history(rpc, "foreign", age=150, server="other")
    monkeypatch.setattr(metrics, "BACKFILL_PAGE_SIZE", 2)
    monkeypatch.setattr(metrics, "BACKFILL_SECONDS", 60)
    first = scan(rpc)
    next(first)
    assert [p.exists() for p in tied] == [False, True, True]
    assert not oldest.exists()
    first.close()
    tied[2].write_text("untouched")
    calls = []
    get = rpc.queue.get

    def track(run_id):
        calls.append(run_id)
        return get(run_id)

    monkeypatch.setattr(rpc.queue, "get", track)
    list(scan(rpc))
    assert calls == ["a", "foreign", "oldest"]
    assert tied[2].read_text() == "untouched"
    assert oldest.exists() and tied[0].exists()
    assert not removed.exists() and not foreign.exists()
    assert not (rpc.runs_directory / "run" / "metrics.json").exists()  # Still running.


def test_backfill_retries_same_page_after_transient_read_errors(tmp_path, monkeypatch, caplog):
    rpc = Host(tmp_path).rpc
    older = history(rpc, "earlier", age=20)
    latest = history(rpc, "newer")
    monkeypatch.setattr(metrics, "BACKFILL_PAGE_SIZE", 1)
    iterator = scan(rpc)
    next(iterator)
    assert latest.exists() and not older.exists()
    pages = []
    read = rpc.queue.history

    def read_page(**kwargs):
        pages.append(kwargs["before"])
        if len(pages) == 1:
            raise OSError("history unavailable")
        return read(**kwargs)

    def disk_error(_):
        raise OSError("disk unavailable")

    monkeypatch.setattr(rpc.queue, "history", read_page)
    with monkeypatch.context() as ctx:
        ctx.setattr(metrics, "shutil", SimpleNamespace(disk_usage=disk_error))
        next(iterator)
        next(iterator)
    next(iterator)
    assert not older.exists() and len(caplog.records) == 1
    list(iterator)
    assert older.exists() and pages[0] == pages[1] and pages[0] is not None


def test_low_space_pauses_and_a_failed_save_does_not_block_the_next_run(tmp_path, monkeypatch):
    rpc = Host(tmp_path).rpc
    failed = history(rpc, "failed-write")
    saved = history(rpc, "succeeds", age=10)
    disk = SimpleNamespace(free=0)
    monkeypatch.setattr(metrics, "shutil", SimpleNamespace(disk_usage=lambda _: disk))
    write = metrics.atomic_write_bytes

    def fail_one(path, content):
        if path == failed:
            raise OSError("temporary failure")
        write(path, content)

    monkeypatch.setattr(metrics, "atomic_write_bytes", fail_one)
    iterator = scan(rpc)
    next(iterator)
    assert not failed.exists() and not saved.exists()
    disk.free = metrics.LOW_DISK_BYTES + 1
    # A slow run must yield before the next one, without dropping the rest of the page.
    monkeypatch.setattr(metrics, "BACKFILL_SECONDS", 0)
    next(iterator)
    assert not failed.exists() and not saved.exists()
    list(iterator)
    assert not failed.exists()
    assert json.loads(saved.read_text())["compute"]["flops"] == 7.1e16
    monkeypatch.setattr(metrics, "atomic_write_bytes", write)
    list(scan(rpc))
    assert failed.exists()
