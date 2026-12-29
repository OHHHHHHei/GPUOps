from __future__ import annotations

import logging
import time
from collections.abc import Callable, Container
from datetime import datetime, timedelta
from typing import Protocol

from pydantic import Field

from gpuops.config import SchedulerSettings
from gpuops.core.capacity import ALLOCATED_STATUSES, gpu_capacity
from gpuops.core.output_disk import OutputDisks
from gpuops.core.queue import ConcurrentUpdate, QueueStore, ResourceConflict
from gpuops.core.queue_wait import QueueWaitTracker
from gpuops.core.resources import GpuResource, ResourceProbe, ServerResourceSnapshot
from gpuops.core.scheduling import assess_schedule_window
from gpuops.models import JobRecord, JobStatus, StrictModel, utc_now

logger = logging.getLogger(__name__)


class LeaseDecision(StrictModel):
    run_id: str
    server_id: str
    gpu_indices: list[int] = Field(min_length=1)
    lease_token: str


class ConfirmationProvider(Protocol):
    """Provide two ordered observations without performing work inline."""

    def confirmation_samples(
        self,
    ) -> tuple[ServerResourceSnapshot, ServerResourceSnapshot] | None: ...


class Scheduler:
    """Conservative per-server scheduler; it only creates leases and never starts processes."""

    def __init__(
        self,
        store: QueueStore,
        probe: ResourceProbe,
        *,
        server_id: str,
        worker_id: str,
        settings: SchedulerSettings | None = None,
        clock: Callable[[], datetime] = utc_now,
        sleeper: Callable[[float], None] = time.sleep,
        confirmation_provider: ConfirmationProvider | None = None,
        gpu_ready: Callable[[GpuResource], bool] | None = None,
        preferred_gpus: Container[int] = (),
    ):
        self.store = store
        self.probe = probe
        self.server_id = server_id
        self.worker_id = worker_id
        self.settings = settings or SchedulerSettings()
        self.clock = clock
        self.sleeper = sleeper
        self.confirmation_provider = confirmation_provider
        # Checked only for GPUs about to be leased, so idle servers run no CUDA checks.
        self.gpu_ready = gpu_ready
        self.preferred_gpus = preferred_gpus
        self._consumed_samples: dict[str, datetime] = {}
        self._waits = QueueWaitTracker(store.root)

    def tick(self) -> list[LeaseDecision]:
        now = self.clock()
        self.store.release_expired_leases(now)
        # Observe the scheduler's own decisions, including early returns when
        # the confirmation pair is unavailable. No extra probes or queue writes.
        reasons: dict[str, str | None] = {}
        decisions = self._schedule(now, reasons)
        try:
            self._waits.observe(reasons, now)
        except Exception:
            # Leases have already been granted. Always pass them to the launcher.
            logger.exception("Could not record queue wait observations")
        return decisions

    def _schedule(self, now: datetime, reasons: dict[str, str | None]) -> list[LeaseDecision]:
        candidates = [
            record
            for record in self.store.list({JobStatus.QUEUED})
            if self._is_candidate(record, now, reasons)
        ]
        if not candidates:
            return []

        if self.confirmation_provider is not None:
            pair = self.confirmation_provider.confirmation_samples()
            if pair is None:
                return []
            first, second = pair
            first_now = self.clock()
            if not self._valid_cached_confirmation_pair(first, second, first_now):
                return []
        else:
            first = self.probe.snapshot()
            first_now = self.clock()
            if not self._usable(first, first_now):
                return []
        candidates = [r for r in candidates if self._is_candidate(r, first_now, reasons)]
        if not candidates:
            return []
        if self.confirmation_provider is None:
            if self.settings.idle_confirmation_delay_seconds:
                self.sleeper(self.settings.idle_confirmation_delay_seconds)
            second = self.probe.snapshot()
        second_now = self.clock()
        # The first sample is historical confirmation; the latest sample must remain fresh.
        if not self._usable(second, second_now):
            return []
        candidates = [r for r in candidates if self._is_candidate(r, second_now, reasons)]
        if not candidates:
            return []

        active = self.store.list(set(ALLOCATED_STATUSES))
        disks = OutputDisks(active)
        first_cards, second_cards = first.by_index(), second.by_index()
        available = set(first_cards).intersection(second_cards)
        # A confirmed pair may serve multiple shared leases in this tick only.
        previous_consumed = self._consumed_samples.copy()
        decisions: list[LeaseDecision] = []
        for record in candidates:
            lease_now = self.clock()
            if not self._usable(second, lease_now):
                break
            if not self._is_candidate(record, lease_now, reasons):
                continue
            disk = record.spec.resources.output_disk
            if disk is not None:
                status = disks.check(disk).status
                if status != "ready":
                    reasons[record.run_id] = (
                        "insufficient_output_space"
                        if status == "low"
                        else "output_disk_unavailable"
                    )
                    continue
            unconfirmed = self._confirmation_blockers(first, second, lease_now, previous_consumed)
            eligible: set[int] = set()
            blocked: set[str] = set()
            request = record.spec.resources
            for index in request.gpus or second_cards.keys():
                if index not in second_cards:
                    blocked.add("gpu_not_found")
                elif index in unconfirmed:
                    blocked.add(unconfirmed[index])
                elif index not in available:
                    blocked.add("cuda_unavailable")
                elif reason := self._gpu_blocker(
                    record, first_cards[index], second_cards[index], active, lease_now
                ):
                    blocked.add(reason)
                else:
                    eligible.add(index)
            enough = len(eligible) >= request.gpu_count
            selected = self._select_ready(record, second_cards, available, eligible)
            if selected is None:
                if enough:
                    reasons[record.run_id] = "cuda_unavailable"
                elif not second_cards:
                    reasons[record.run_id] = "gpu_status_unavailable"
                elif not request.gpus and len(second_cards) < request.gpu_count:
                    reasons[record.run_id] = "insufficient_gpu_count"
                else:
                    # One interval can have several causes, but counts only once.
                    reasons[record.run_id] = "+".join(sorted(blocked))
                continue
            if self.gpu_ready is not None:
                # CUDA checks can take seconds; lease only with still-fresh evidence.
                lease_now = self.clock()
                if not self._usable(second, lease_now):
                    break
                if not self._is_candidate(record, lease_now, reasons):
                    continue
                unconfirmed = self._confirmation_blockers(
                    first, second, lease_now, previous_consumed
                )
                if any(i in unconfirmed for i in selected):
                    continue
            try:
                leased = self.store.lease(
                    record.run_id,
                    server_id=self.server_id,
                    gpu_indices=selected,
                    gpu_uuids={index: second_cards[index].uuid for index in selected},
                    samples=(first, second),
                    max_jobs_per_gpu=self.settings.max_jobs_per_gpu,
                    worker_id=self.worker_id,
                    ttl=timedelta(seconds=self.settings.lease_ttl_seconds),
                    expected_revision=record.revision,
                    now=lease_now,
                )
            except (ConcurrentUpdate, ResourceConflict):
                reasons[record.run_id] = "lease_conflict"
                continue
            reasons[record.run_id] = None
            active.append(leased)
            disks.add(leased)
            for index in selected:
                gpu = second_cards[index]
                self._consumed_samples[gpu.uuid] = gpu.sampled_at or second.sampled_at
            assert leased.allocation is not None
            decisions.append(
                LeaseDecision(
                    run_id=leased.run_id,
                    server_id=self.server_id,
                    gpu_indices=selected,
                    lease_token=leased.allocation.lease_token,
                )
            )
        return decisions

    def _valid_cached_confirmation_pair(
        self,
        first: ServerResourceSnapshot,
        second: ServerResourceSnapshot,
        now: datetime,
    ) -> bool:
        gap = (second.sampled_at - first.sampled_at).total_seconds()
        if not 0 < gap <= 45:
            return False
        if not first.healthy or first.error or first.server_id != self.server_id:
            return False
        return self._usable(second, now)

    def _confirmation_blockers(
        self,
        first: ServerResourceSnapshot,
        second: ServerResourceSnapshot,
        now: datetime,
        previous_consumed: dict[str, datetime],
    ) -> dict[int, str]:
        """Explain missing confirmation for each device in the latest sample."""
        previous = first.by_index()
        blocked: dict[int, str] = {}
        for index, latest in second.by_index().items():
            earlier = previous.get(index)
            second_at = latest.sampled_at or second.sampled_at
            age = (now - second_at).total_seconds()
            if latest.error or not 0 <= age <= self.settings.max_snapshot_age_seconds:
                blocked[index] = "gpu_status_unavailable"
            elif earlier is None or earlier.uuid != latest.uuid or earlier.error:
                blocked[index] = "awaiting_confirmation"
            elif (
                self.confirmation_provider is not None
                or latest.sampled_at is not None
                or earlier.sampled_at is not None
            ):
                first_at = earlier.sampled_at or first.sampled_at
                consumed = previous_consumed.get(latest.uuid)
                if not 2 <= (second_at - first_at).total_seconds() <= 45 or (
                    consumed is not None and second_at <= consumed
                ):
                    blocked[index] = "awaiting_confirmation"
        return blocked

    def _gpu_blocker(
        self,
        record: JobRecord,
        first: GpuResource,
        latest: GpuResource,
        active: list[JobRecord],
        now: datetime,
    ) -> str | None:
        request = record.spec.resources
        for gpu in (latest, first):
            capacity = gpu_capacity(
                gpu,
                active,
                server_id=self.server_id,
                now=now,
                max_jobs_per_gpu=self.settings.max_jobs_per_gpu,
            )
            reason = capacity.blocker(request)
            if reason is None:
                continue
            if gpu is not latest:
                return "awaiting_confirmation"
            if gpu.memory_total_mib is not None and gpu.memory_total_mib < request.memory_mib:
                return "insufficient_total_memory"
            if reason == "gpu_occupied" and not capacity.jobs:
                return "external_process" if gpu.process_count else "gpu_not_idle"
            return "gpu_status_unavailable" if reason == "unknown" else reason
        return None

    def _is_candidate(
        self, record: JobRecord, now: datetime, reasons: dict[str, str | None]
    ) -> bool:
        window = assess_schedule_window(record, server_id=self.server_id, now=now)
        reasons[record.run_id] = (
            window.blocker.value if window.blocker else "gpu_status_unavailable"
        )
        return window.eligible

    def _usable(self, snapshot: ServerResourceSnapshot, now: datetime) -> bool:
        return snapshot.is_usable(
            self.server_id,
            self.settings.max_snapshot_age_seconds,
            now,
        )

    def _select_ready(
        self,
        record: JobRecord,
        cards: dict[int, GpuResource],
        available: set[int],
        eligible: set[int],
    ) -> list[int] | None:
        """Drop CUDA failures for the rest of this tick and try another candidate GPU."""
        request = record.spec.resources
        while True:
            # Reuse temporary holds first, without changing job order or explicit pinning.
            selected = (
                request.gpus
                or sorted(eligible, key=lambda index: (index not in self.preferred_gpus, index))[
                    : request.gpu_count
                ]
            )
            if len(selected) != request.gpu_count or not eligible.issuperset(selected):
                return None
            if self.gpu_ready is None:
                return selected
            unready = {index for index in selected if not self.gpu_ready(cards[index])}
            if not unready:
                return selected
            available.difference_update(unready)
            eligible.difference_update(unready)
