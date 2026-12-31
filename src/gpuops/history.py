"""Shared ordering and opaque cursor for the multi-server job history."""

from __future__ import annotations

import base64
import binascii
import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field

from gpuops.models import JobSummary, StrictModel

HistoryKey = tuple[datetime, str, str]


class RecapCompute(StrictModel):
    """One whole-run model FLOP count, without per-phase measurements."""

    status: Literal["reported", "incomplete", "none", "not_saved", "implausible"]
    flops: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class RecapItem(StrictModel):
    """The selected fields for one run, without its executable or environment."""

    summary: JobSummary
    details: dict[str, str] = Field(default_factory=dict)
    compute: RecapCompute | None = None
    queue_wait: dict[str, Any] | None = None
    exit_code: int | None = None
    console_incomplete: bool = False
    observation: dict[str, Any] | None = None
    observation_error: str | None = None


class RecapPage(StrictModel):
    jobs: list[RecapItem]
    errors: list[dict[str, str]]
    next_cursor: str | None


def encode_cursor(key: HistoryKey) -> str:
    finished_at, run_id, server_id = key
    payload = json.dumps(
        [finished_at.astimezone(timezone.utc).isoformat(), run_id, server_id],
        separators=(",", ":"),
    ).encode()
    return base64.urlsafe_b64encode(payload).decode().rstrip("=")


def decode_cursor(cursor: str | None) -> HistoryKey | None:
    if cursor is None:
        return None
    try:
        if not isinstance(cursor, str) or not 1 <= len(cursor) <= 1024:
            raise ValueError
        values = json.loads(
            base64.b64decode(cursor + "=" * (-len(cursor) % 4), altchars=b"-_", validate=True)
        )
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError
        if not all(isinstance(value, str) and value for value in values):
            raise ValueError
        finished_at = datetime.fromisoformat(values[0])
        if finished_at.tzinfo is None:
            raise ValueError
        return finished_at.astimezone(timezone.utc), values[1], values[2]
    except (ValueError, TypeError, OverflowError, binascii.Error) as error:
        raise ValueError("invalid history cursor") from error
