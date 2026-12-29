"""Persisted completion events and their independent model/email delivery."""

from __future__ import annotations

import fcntl
import os
import shlex
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import UUID, uuid4

from pydantic import Field

from gpuops.contracts import RunId
from gpuops.file_io import atomic_write_bytes
from gpuops.followup_delivery import BUILTIN_HARNESSES, ORCA_CHAT
from gpuops.followup_registration import validate_receipt_session
from gpuops.local_index import invalidate_idle_index
from gpuops.models import JobRecord, StrictModel, utc_now
from gpuops.watch import job_outcome

# Validation errors may quote private values from a damaged record.
UNREADABLE_FOLLOWUP = "Could not read the saved follow-up. Check the local record."


class Followup(StrictModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: RunId
    server_id: str
    ssh_host: str
    harness: str = "codex-desktop"
    thread_id: str
    workspace: str
    action: str
    group_id: str | None = None
    mode: Literal["per_job", "all_terminal"] = "per_job"
    context: dict[str, str] = Field(default_factory=dict)
    outcomes: list[dict[str, Any]] = Field(default_factory=list)
    resume: bool = True
    notify: Literal["none", "terminal", "analysis_complete"] = "none"
    status: Literal[
        "ready",
        "sending",
        "delivery_unknown",
        "queued",
        "received",
        "completed",
        "stopped",
        "observed",
    ] = "ready"
    created_at: datetime = Field(default_factory=utc_now)
    checked_at: datetime | None = None
    queued_at: datetime | None = None
    received_at: datetime | None = None
    completed_at: datetime | None = None
    job: JobRecord | None = None
    message: str | None = None
    receipt: str | None = None
    error: str | None = None
    summary: str | None = None
    needs_user: bool = False
    email_sent_at: datetime | None = None
    email_error: str | None = None
    email_attempts: int = 0
    email_next_attempt_at: datetime | None = None

    def trigger_outcomes(self) -> list[dict[str, Any]]:
        """Return only the jobs this event asks the receiving chat to handle."""
        if self.mode == "all_terminal" and self.outcomes:
            return self.outcomes
        for row in self.outcomes:
            if (row.get("server_id"), row.get("run_id")) == (self.server_id, self.run_id):
                return [row]
        return [job_outcome(self.server_id, self.run_id, self.job)]

    def receipt_target(self) -> str:
        if self.harness == ORCA_CHAT or self.harness in BUILTIN_HARNESSES:
            return self.id
        return f"{self.id} --session {shlex.quote(self.thread_id)}"


class FollowupStore:
    def __init__(self, directory: Path):
        self.directory = directory.expanduser()
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)

    @contextmanager
    def lock(self) -> Iterator[None]:
        # launchd checks and Agent acknowledgements both update these records.
        with (self.directory / "followups.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _path(self, followup_id: str) -> Path:
        return self.directory / f"{UUID(followup_id)}.json"

    def get(self, followup_id: str) -> Followup:
        return Followup.model_validate_json(self._path(followup_id).read_bytes())

    def scan(self) -> tuple[list[Followup], list[dict[str, str]]]:
        """Read every record; an unreadable one is reported instead of blocking the rest."""
        followups: list[Followup] = []
        invalid: list[dict[str, str]] = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                followups.append(Followup.model_validate_json(path.read_bytes()))
            except (OSError, ValueError):
                invalid.append({"path": str(path), "error": UNREADABLE_FOLLOWUP})
        return followups, invalid

    def list(self) -> list[Followup]:
        return self.scan()[0]

    def save(self, followup: Followup) -> None:
        invalidate_idle_index(self.directory)
        atomic_write_bytes(self._path(followup.id), followup.model_dump_json(indent=2).encode())

    def acknowledge(
        self,
        followup_id: str,
        *,
        summary: str | None = None,
        session_id: str | None = None,
        needs_user: bool = False,
    ) -> tuple[Followup, bool]:
        if summary is not None and not summary.strip():
            raise ValueError("completion requires a nonempty analysis summary")
        with self.lock():
            followup = self.get(followup_id)
            validate_receipt_session(followup.harness, followup.thread_id, session_id)
            if followup.status not in {
                "sending",
                "queued",
                "delivery_unknown",
                "received",
                "completed",
            }:
                raise ValueError("the follow-up has not been delivered")
            first_receipt = followup.status not in {"received", "completed"}
            if followup.status != "completed":
                followup.received_at = followup.received_at or utc_now()
                if followup.status != "received":
                    followup.error = None
                followup.status = "received"
                if summary is not None:
                    followup.status = "completed"
                    followup.completed_at = utc_now()
                    followup.summary = summary
                    followup.needs_user = needs_user
                self.save(followup)
            return followup, first_receipt


def completion_message(followup: Followup) -> str:
    """Wake the original chat without replaying the research plan or job snapshots."""
    counts = Counter(row.get("status") or "unknown" for row in followup.trigger_outcomes())
    summary = ", ".join(f"{count} {status}" for status, count in counts.items())
    return (
        f"[GPUOps completion] {summary}. Run this first. "
        "Continue only if ok=true and first_receipt=true.\n"
        f"gpuops followup acknowledge {followup.receipt_target()} --json"
    )


class CodexQueue:
    """Use Codex's durable queue; a queue receipt is not a model execution receipt."""

    def __init__(self, executable: str, codex_home: str):
        self.executable = executable
        self.codex_home = codex_home

    def send(self, followup: Followup) -> subprocess.CompletedProcess[str]:
        assert followup.message is not None
        return subprocess.run(
            [
                self.executable,
                "queue",
                "--thread",
                followup.thread_id,
                "--message",
                followup.message,
            ],
            cwd=followup.workspace,
            env={
                **os.environ,
                "CODEX_HOME": self.codex_home,
                "PATH": f"{Path(self.executable).parent}:{os.environ.get('PATH', os.defpath)}",
            },
            capture_output=True,
            # The message goes in argv and the exit status decides acceptance; stdout is
            # only kept as receipt text, so odd bytes there must not hide a success.
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )


class CompletionDelivery(Protocol):
    def send(self, followup: Followup) -> subprocess.CompletedProcess[str]: ...


def recover_interrupted(store: FollowupStore, records: list[Followup]) -> None:
    """Convert claims left by a previous round while holding both locks."""
    for followup in records:
        if followup.status == "sending":
            followup.status = "delivery_unknown"
            followup.error = "interrupted delivery; verify the original chat before retrying"
            store.save(followup)


def pending_email(followup: Followup) -> bool:
    return followup.email_sent_at is None and (
        (
            followup.notify == "terminal"
            and followup.status != "stopped"
            and followup.job is not None
            and followup.job.status.terminal
        )
        or (followup.notify == "analysis_complete" and followup.status == "completed")
    )


def pending_delivery(followup: Followup, retryable: set[str]) -> bool:
    return followup.status in {"ready", "sending"} or (
        followup.status == "delivery_unknown" and followup.harness in retryable
    )


def deliver_followups(
    store: FollowupStore,
    delivery: CompletionDelivery,
    enabled: Callable[[], bool],
    retryable: set[str],
    report: Callable[[str, Exception], None] | None = None,
) -> None:
    from gpuops.followup_delivery import send_followup_email

    with store.lock():
        if not enabled():
            return
        ids = [
            row.id for row in store.list() if pending_delivery(row, retryable) or pending_email(row)
        ]

    def isolated(followup_id: str, step: Callable[..., None], *args: Any) -> None:
        # One broken event must not hold back the other deliveries and emails.
        try:
            step(store, followup_id, *args)
        except Exception as error:
            if report is None:
                raise
            report(followup_id, error)

    for followup_id in ids:
        isolated(followup_id, _deliver_event, delivery, enabled, retryable)
        isolated(followup_id, _deliver_email, send_followup_email, enabled)


def _deliver_event(
    store: FollowupStore,
    followup_id: str,
    delivery: CompletionDelivery,
    enabled: Callable[[], bool],
    retryable: set[str],
) -> None:
    with store.lock():
        if not enabled():
            return
        followup = store.get(followup_id)
        if followup.status != "ready" and not (
            followup.status == "delivery_unknown" and followup.harness in retryable
        ):
            return
        followup.checked_at = utc_now()
        followup.status = "sending" if followup.resume else "observed"
        store.save(followup)
        if not followup.resume:
            return

    error_message: str | None = None
    receipt: str | None = None
    status: Literal["ready", "queued", "delivery_unknown"] = "ready"
    try:
        result = delivery.send(followup)
    except OSError as error:
        # The delivery command could not start, so nothing reached the Harness.
        error_message = str(error)
    except subprocess.TimeoutExpired:
        status = "delivery_unknown"
        error_message = "delivery timed out; acceptance is uncertain"
    except Exception as error:
        # Once the command may have run, a failure cannot prove the message was rejected.
        status = "delivery_unknown"
        error_message = str(error) or error.__class__.__name__
    else:
        if result.returncode == 0:
            status = "queued"
            receipt = result.stdout.strip()
        else:
            error_message = result.stderr.strip() or "Harness rejected the message"

    with store.lock():
        latest = store.get(followup_id)
        if latest.status == "sending":
            latest.status = status
        latest.error = error_message
        if status == "queued":
            latest.queued_at = utc_now()
            latest.receipt = receipt
        store.save(latest)


_EMAIL_RETRY_INITIAL = timedelta(minutes=1)
_EMAIL_RETRY_MAX = timedelta(hours=1)


def _email_retry_delay(attempts: int) -> timedelta:
    # Repeated SMTP logins with bad credentials can get the account throttled or locked.
    return min(_EMAIL_RETRY_INITIAL * 2 ** min(attempts - 1, 6), _EMAIL_RETRY_MAX)


def _deliver_email(
    store: FollowupStore,
    followup_id: str,
    sender: Callable[[Followup], None],
    enabled: Callable[[], bool],
) -> None:
    with store.lock():
        if not enabled():
            return
        followup = store.get(followup_id)
        now = utc_now()
        if not pending_email(followup) or (
            followup.email_next_attempt_at is not None and now < followup.email_next_attempt_at
        ):
            return

    error_message = None
    try:
        sender(followup)
    except (OSError, RuntimeError, ValueError) as error:
        error_message = str(error)

    with store.lock():
        latest = store.get(followup_id)
        if error_message is None:
            latest.email_sent_at = utc_now()
            latest.email_error = None
            latest.email_next_attempt_at = None
        else:
            latest.email_attempts += 1
            latest.email_error = error_message
            latest.email_next_attempt_at = now + _email_retry_delay(latest.email_attempts)
        store.save(latest)
