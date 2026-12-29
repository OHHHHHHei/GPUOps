"""Per-run lower bounds from the existing per-device process samples."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import AwareDatetime, Field, FiniteFloat

from gpuops.core.resources import GpuGroupMemory, GpuResource, ServerResourceSnapshot
from gpuops.file_io import atomic_write_bytes
from gpuops.models import JobRecord, JobStatus, LaunchInfo, StrictModel
from gpuops.worker.process_identity import parse_proc_start_ticks, read_procfs_record

logger = logging.getLogger(__name__)


def _belongs_to(group: GpuGroupMemory, launch: LaunchInfo, proc_root: Path) -> bool:
    """Account for launchers whose GPU workers create their own process groups."""
    if group.boot_id != launch.boot_id or launch.start_ticks is None:
        return False
    if group.pgid == launch.pid:
        return group.leader_start_ticks == launch.start_ticks
    pid = group.pgid
    latest = group.leader_start_ticks
    while pid > 1 and latest >= launch.start_ticks:
        record = read_procfs_record(pid, proc_root, suppress_os_errors=True)
        if not record or record.boot_id != launch.boot_id:
            return False
        try:
            started = parse_proc_start_ticks(record.stat_fields)
            parent = int(record.stat_fields[1])
        except (IndexError, ValueError):
            return False
        if started > latest or (pid == group.pgid and started != group.leader_start_ticks):
            return False
        if pid == launch.pid:
            return started == launch.start_ticks
        pid, latest = parent, started
    return False


class _Card(StrictModel):
    peak: int | None = Field(default=None, ge=0)
    samples: int = Field(default=0, ge=0)
    last: AwareDatetime | None = None
    gap: FiniteFloat = 0

    def observe(
        self, gpu: GpuResource, launch: LaunchInfo, partial: set[tuple[str, int]], proc_root: Path
    ) -> bool:
        at = gpu.sampled_at
        if gpu.error or at is None or at < launch.started_at or (self.last and at <= self.last):
            return False
        if not launch.external_id or launch.start_ticks is None or not launch.boot_id:
            return False
        groups = [g for g in gpu.group_memory if _belongs_to(g, launch, proc_root)]
        if not groups or any((gpu.uuid, group.pgid) in partial for group in groups):
            return False
        usage = sum(g.memory_mib for g in groups)
        if gpu.memory_used_mib is None or usage > gpu.memory_used_mib:
            return False
        self.gap = max(self.gap, (at - (self.last or launch.started_at)).total_seconds())
        self.last = at
        self.samples += 1
        self.peak = max(self.peak or 0, usage)
        return True


class _Run(StrictModel):
    started: AwareDatetime
    cards: dict[int, _Card]


def _read(path: Path, launch: LaunchInfo) -> _Run | None:
    try:
        run = _Run.model_validate_json(path.read_bytes())
        return run if run.started == launch.started_at else None
    except (OSError, ValueError):
        return None


def memory_peaks(root: Path, job: JobRecord, now: datetime) -> list[dict[str, Any]]:
    if job.launch is None:
        return []
    run = _read(root / job.run_id / "memory.json", job.launch)
    if not run:
        return []
    end = job.finished_at or now
    return [
        {
            "gpu_index": index,
            "observed_peak_mib": card.peak,
            "samples": card.samples,
            "max_gap_seconds": round(
                max(card.gap, (end - (card.last or run.started)).total_seconds()), 1
            ),
        }
        for index, card in run.cards.items()
    ]


class MemoryObserver:
    """Publish one small record per changed run. Sampling remains read-only to scheduling."""

    def __init__(self, root: Path, *, proc_root: Path = Path("/proc")):
        self.root = root
        self.proc_root = proc_root
        self.runs: dict[str, _Run] = {}
        self.unsaved: set[str] = set()

    def observe(
        self, jobs: list[JobRecord], fresh: ServerResourceSnapshot, raw: list[dict[str, Any]]
    ) -> None:
        by_uuid = {gpu.uuid: gpu for gpu in fresh.gpus}
        by_index = fresh.by_index()
        # A summed process group can omit one rank whose usage was unavailable.
        partial = {
            (card["uuid"], process["pgrp"])
            for card in raw
            for process in card.get("processes") or ()
            if process.get("gpu_memory_usage") is None and process.get("pgrp") is not None
        }
        current: dict[str, _Run] = {}
        for job in jobs:
            launch, allocation = job.launch, job.allocation
            if (
                job.status not in {JobStatus.RUNNING, JobStatus.CANCEL_REQUESTED}
                or not launch
                or not allocation
                or allocation.server_id != fresh.server_id
            ):
                continue
            path = self.root / job.run_id / "memory.json"
            run = self.runs.get(job.run_id) or _read(path, launch)
            changed = run is None
            if run is None:
                run = _Run(
                    started=launch.started_at, cards={i: _Card() for i in allocation.gpu_indices}
                )
            current[job.run_id] = run
            for index, card in run.cards.items():
                uuid = allocation.gpu_uuids.get(index)
                gpu = by_uuid.get(uuid) if uuid else by_index.get(index)
                if gpu and (gpu.uuid, launch.pid) not in partial:
                    changed |= card.observe(gpu, launch, partial, self.proc_root)
            if changed or job.run_id in self.unsaved:
                try:
                    atomic_write_bytes(path, run.model_dump_json().encode(), durable=False)
                    self.unsaved.discard(job.run_id)
                except OSError as error:
                    if job.run_id not in self.unsaved:
                        logger.warning(
                            "Unable to save GPU memory samples for %s: %s", job.run_id, error
                        )
                    self.unsaved.add(job.run_id)
        self.runs = current
        self.unsaved.intersection_update(current)
