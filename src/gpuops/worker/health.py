"""Describe whether running jobs show activity, using only local evidence.

The observer reports facts for queries. It never signals a process, changes a
job, or sends a notification. Changes into and out of a suspicious status are
kept beside the job's other run files for later review.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import TypeAdapter

from gpuops.compute import PREFIX as COMPUTE_PREFIX
from gpuops.compute import parse_record as parse_compute
from gpuops.core.resources import ServerResourceSnapshot
from gpuops.file_io import atomic_write_bytes
from gpuops.models import JobRecord, OutputDiskStatus, StrictModel, utc_now
from gpuops.progress import ANSI, parse_record
from gpuops.progress import PREFIX as PROGRESS_PREFIX
from gpuops.worker.process_identity import ProcessStat, read_boot_id, scan_processes

logger = logging.getLogger(__name__)

OBSERVE_INTERVAL = timedelta(seconds=60)
QUIET_LIMIT = timedelta(minutes=20)
EXIT_LIMIT = timedelta(minutes=5)
PROGRESS_LIMIT = timedelta(minutes=30)
PROGRESS_GAP_FACTOR = 5
# Idle threads wake up now and then. This is a share of one CPU core.
ACTIVE_CPU_SHARE = 0.05
ACTIVE_GPU_PERCENT = 5.0
RECENT_SPACE_MESSAGE = timedelta(seconds=90)
LOG_TAIL_BYTES = 64 * 1024
# Printed by examples/checkpoint.example.py while it waits for space.
SPACE_PREFIX = "Checkpoint not saved:"
HISTORY_FILENAME = "health.json"
HISTORY_LIMIT = 8

Status = Literal[
    "active", "waiting_for_space", "possibly_stalled", "possibly_not_exiting", "unknown"
]


class JobHealth(StrictModel):
    status: Status
    message: str
    observed_at: datetime | None = None
    last_activity_at: datetime | None = None


class HealthEvent(StrictModel):
    status: Status
    message: str
    observed_at: datetime


_HISTORY = TypeAdapter(list[HealthEvent])


def read_health_history(run_directory: Path) -> list[HealthEvent]:
    """Return saved changes, or nothing when the file is missing or unreadable."""

    try:
        return _HISTORY.validate_json((run_directory / HISTORY_FILENAME).read_bytes())
    except (OSError, ValueError):
        return []


def unknown_health(message: str) -> dict[str, Any]:
    return JobHealth(status="unknown", message=message).model_dump(mode="json")


@dataclass(slots=True)
class _Progress:
    phase: str
    current: int
    total: int | None
    advanced_at: datetime
    longest_gap: timedelta = timedelta(0)

    @property
    def complete(self) -> bool:
        return self.total is not None and self.current >= self.total

    def __str__(self) -> str:
        return f"{self.phase} {self.current}/{'?' if self.total is None else self.total}"


@dataclass(slots=True)
class _Log:
    modified_at: datetime | None = None
    last_line: str = ""
    progress: _Progress | None = None


@dataclass(slots=True)
class _Track:
    """Process evidence that exists only while this Worker is running."""

    launch: tuple[int, int | None]
    ticks: dict[tuple[int, int], int] = field(default_factory=dict)
    since: datetime | None = None
    observed_at: datetime | None = None
    active_at: datetime | None = None
    leader_exited_at: datetime | None = None
    cpu_busy: bool | None = None


class JobHealthObserver:
    def __init__(
        self,
        logs_directory: Path,
        runs_directory: Path,
        *,
        gpu_snapshot: Callable[[], ServerResourceSnapshot] | None = None,
        clock: Callable[[], datetime] = utc_now,
        proc_root: Path = Path("/proc"),
        interval: timedelta = OBSERVE_INTERVAL,
    ) -> None:
        self.logs_directory = logs_directory
        self.runs_directory = runs_directory
        self.gpu_snapshot = gpu_snapshot
        self.clock = clock
        self.proc_root = proc_root
        self.interval = interval
        self._tracks: dict[str, _Track] = {}
        self._latest: dict[str, JobHealth] = {}
        self._history: dict[str, list[HealthEvent]] = {}
        self._unsaved: set[str] = set()
        self._observed_at: datetime | None = None

    def observe(
        self, running: Iterable[JobRecord], output_disks: Mapping[str, OutputDiskStatus]
    ) -> dict[str, JobHealth]:
        """Refresh once per interval and return the latest result for running jobs."""

        records = {record.run_id: record for record in running}
        now = self.clock()
        due = self._observed_at is None or not (
            timedelta(0) <= now - self._observed_at < self.interval
        )
        if due:
            self._observed_at = now
            self._tracks = {key: self._tracks[key] for key in records if key in self._tracks}
            processes = scan_processes(self.proc_root) if records else None
            boot_id = read_boot_id(self.proc_root) if records else None
            gpus = self._gpu_utilization() if records else {}
            self._latest = {
                run_id: self._observe(
                    record, now, processes, boot_id, gpus, output_disks.get(run_id)
                )
                for run_id, record in records.items()
            }
            self._history = {key: self._history[key] for key in records if key in self._history}
            self._unsaved &= records.keys()
            for run_id, health in self._latest.items():
                self._remember(run_id, health, now)
        return {key: value for key, value in self._latest.items() if key in records}

    def _remember(self, run_id: str, health: JobHealth, now: datetime) -> None:
        """Save a change into, between or out of suspicious statuses."""

        directory = self.runs_directory / run_id
        if run_id not in self._history:
            self._history[run_id] = read_health_history(directory)
        events = self._history[run_id]
        last = events[-1] if events else None
        if health.status == "active":
            # A restarted Worker measures silence again. That alone is not recovery.
            changed = (
                last is not None
                and last.status != "active"
                and health.last_activity_at is not None
                and health.last_activity_at > last.observed_at
            )
        else:
            changed = health.status != "unknown" and (last is None or last.status != health.status)
        if changed:
            events.append(
                HealthEvent(status=health.status, message=health.message, observed_at=now)
            )
            del events[:-HISTORY_LIMIT]
            self._unsaved.add(run_id)
        if run_id not in self._unsaved:
            return
        try:
            atomic_write_bytes(
                directory / HISTORY_FILENAME, _HISTORY.dump_json(events), durable=False
            )
        except OSError as error:
            # The disk may be full. Try again with the next sample.
            if changed:
                logger.warning("Could not save the health history of %s: %s", run_id, error)
        else:
            self._unsaved.discard(run_id)

    def _gpu_utilization(self) -> dict[str, float]:
        if self.gpu_snapshot is None:
            return {}
        return {
            gpu.uuid: gpu.utilization_percent
            for gpu in self.gpu_snapshot().gpus
            if gpu.utilization_percent is not None and not gpu.error
        }

    def _observe(
        self,
        record: JobRecord,
        now: datetime,
        processes: dict[int, ProcessStat] | None,
        boot_id: str | None,
        gpus: Mapping[str, float],
        disk: OutputDiskStatus | None,
    ) -> JobHealth:
        launch = record.launch
        if launch is None:
            return JobHealth(status="unknown", message="The job has no launch record.")
        identity = (launch.pid, launch.start_ticks)
        track = self._tracks.get(record.run_id)
        if track is None or track.launch != identity:
            track = self._tracks[record.run_id] = _Track(identity)

        alive: int | None = None
        if processes is not None and boot_id is not None and boot_id == launch.boot_id:
            alive = _update_processes(track, processes, now)
        if alive is None:
            # Without process evidence, silence proves nothing. Start over later.
            track = self._tracks[record.run_id] = _Track(identity)

        # Utilization belongs to the card, so it only helps for an exclusive job.
        if (
            record.spec.resources.exclusive
            and record.allocation is not None
            and any(
                gpus.get(uuid, 0.0) >= ACTIVE_GPU_PERCENT
                for uuid in record.allocation.gpu_uuids.values()
            )
        ):
            track.active_at = now
        log = _read_log(self.logs_directory / record.run_id / "console.log", launch.started_at, now)
        return _assess(track, alive, log, disk, launch.started_at, now)


def _update_processes(
    track: _Track, processes: dict[int, ProcessStat], now: datetime
) -> int | None:
    """Refresh CPU evidence and return the number of live job processes."""

    pid, start_ticks = track.launch
    leader = processes.get(pid)
    if start_ticks is None or (leader is not None and leader.start_ticks != start_ticks):
        return None
    # The job starts in its own session. Launchers such as torchrun create more
    # sessions, so follow children too and remember them if a parent exits.
    members = {
        key
        for key, item in processes.items()
        if item.session == pid or (key, item.start_ticks) in track.ticks
    }
    children: dict[int, list[int]] = {}
    for key, item in processes.items():
        children.setdefault(item.ppid, []).append(key)
    pending = list(members)
    while pending:
        for child in children.get(pending.pop(), ()):
            if child not in members:
                members.add(child)
                pending.append(child)

    ticks = {
        (key, processes[key].start_ticks): processes[key].cpu_ticks
        for key in members
        if processes[key].state not in "ZX"
    }
    if track.since is None or track.observed_at is None:
        track.since = now
    else:
        elapsed = (now - track.observed_at).total_seconds()
        used = sum(max(0, value - track.ticks.get(key, 0)) for key, value in ticks.items())
        if elapsed > 0:
            share = used / os.sysconf("SC_CLK_TCK") / elapsed
            track.cpu_busy = share >= ACTIVE_CPU_SHARE
            if track.cpu_busy:
                track.active_at = now
    track.ticks = ticks
    track.observed_at = now
    if leader is not None and leader.state not in "ZX":
        track.leader_exited_at = None
    elif track.leader_exited_at is None:
        track.leader_exited_at = now
    return len(ticks)


def _assess(
    track: _Track,
    alive: int | None,
    log: _Log,
    disk: OutputDiskStatus | None,
    started_at: datetime,
    now: datetime,
) -> JobHealth:
    progress = log.progress
    activity = [
        value
        for value in (
            track.active_at,
            log.modified_at,
            progress.advanced_at if progress is not None else None,
        )
        if value is not None
    ]
    last_activity = max(activity, default=None)

    def health(status: Status, message: str) -> JobHealth:
        return JobHealth(
            status=status, message=message, observed_at=now, last_activity_at=last_activity
        )

    if log.last_line.startswith(SPACE_PREFIX) and (
        not track.cpu_busy
        or (log.modified_at is not None and now - log.modified_at <= RECENT_SPACE_MESSAGE)
    ):
        return health("waiting_for_space", "The latest log line reports a checkpoint out of space.")

    # Without CPU evidence there is no quiet period to measure.
    quiet = (
        now - max([track.since, started_at, *activity]) if track.since is not None else timedelta(0)
    )
    if alive and track.leader_exited_at is not None:
        remaining = f"The main process exited, but {alive} child process(es) remain"
        if min(quiet, now - track.leader_exited_at) >= EXIT_LIMIT:
            return health("possibly_not_exiting", f"{remaining} without activity.")
        return health("active", f"{remaining}.")

    if progress is not None and not progress.complete:
        # Repeated records with the same count are not progress. Other output is
        # a sign that the job moved on to work it does not report.
        moved = progress.advanced_at
        if log.modified_at is not None and parse_record(log.last_line) is None:
            moved = max(moved, log.modified_at)
        limit = max(PROGRESS_LIMIT, PROGRESS_GAP_FACTOR * progress.longest_gap)
        if now - moved >= limit:
            return health(
                "possibly_stalled",
                f"Progress has stayed at {progress} for {_minutes(now - progress.advanced_at)}.",
            )

    if quiet >= QUIET_LIMIT:
        silence = f"No CPU activity or new log output for {_minutes(quiet)}"
        if disk is not None and disk.status != "ready":
            return health("waiting_for_space", f"{silence}, and the output disk is {disk.status}.")
        if progress is not None and progress.complete:
            return health("possibly_not_exiting", f"{silence} after progress reached {progress}.")
        return health("possibly_stalled", f"{silence}.")

    if last_activity is None or now - last_activity >= QUIET_LIMIT:
        return health("unknown", "There is not enough evidence yet.")
    if progress is not None and last_activity - progress.advanced_at < QUIET_LIMIT:
        return health("active", f"Progress reached {progress}.")
    return health("active", "The job has recent activity. Progress is not reported.")


def _read_log(path: Path, started_at: datetime, now: datetime) -> _Log:
    try:
        with path.open("rb") as handle:
            info = os.fstat(handle.fileno())
            handle.seek(max(0, info.st_size - LOG_TAIL_BYTES))
            content = handle.read(LOG_TAIL_BYTES)
    except OSError:
        return _Log()
    if not info.st_size:
        return _Log()
    lines = [
        ANSI.sub("", line) if PROGRESS_PREFIX in line or COMPUTE_PREFIX in line else line
        for line in content.decode("utf-8", errors="replace").replace("\r", "\n").split("\n")
        if line.strip()
    ]
    # A compute report is not other output that shows the job moved on.
    lines = [line for line in lines if parse_compute(line) is None]
    return _Log(
        modified_at=min(now, datetime.fromtimestamp(info.st_mtime, timezone.utc)),
        last_line=lines[-1].strip() if lines else "",
        progress=_read_progress(lines, started_at, now),
    )


def _read_progress(lines: list[str], started_at: datetime, now: datetime) -> _Progress | None:
    latest: _Progress | None = None
    for line in lines:
        record = parse_record(line)
        if record is None:
            continue
        phase, current, total = record.phase, record.current, record.total
        at = datetime.fromtimestamp(record.timestamp, timezone.utc)
        if not started_at - timedelta(seconds=2) <= at <= now + timedelta(seconds=5):
            continue
        at = min(at, now)
        if (
            latest is None
            or (phase, total) != (latest.phase, latest.total)
            or current < latest.current
        ):
            latest = _Progress(phase, current, total, at)
        elif current > latest.current:
            latest.longest_gap = max(latest.longest_gap, at - latest.advanced_at)
            latest.current, latest.advanced_at = current, at
    return latest


def _minutes(value: timedelta) -> str:
    return f"{int(value.total_seconds() // 60)} minutes"
