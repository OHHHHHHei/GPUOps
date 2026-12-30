"""Read the optional compute records a job writes to stdout, and derive FLOP/s and MFU.

GPUOps cannot measure model FLOPs. It only divides what the program reports.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gpuops.progress import ANSI, iso

PREFIX = "GPUOPS_COMPUTE "
FIELDS = {"phase", "flops", "elapsed_seconds", "timestamp", "precision"}
# A restored clock would average over time this run did not spend.
CLOCK_SLACK_SECONDS = 60

# Dense theoretical peaks in TFLOP/s per card, at the published boost clock.
# FP16 and BF16 use the FP32-accumulate rows. Sources are in docs/COMPUTE.md.
PEAK_TFLOPS: dict[str, dict[str, float]] = {
    "GeForce RTX 3090": {"fp32": 35.6, "tf32": 35.6, "fp16": 71.0, "bf16": 71.0},
}


@dataclass(frozen=True, slots=True)
class ComputeRecord:
    """Useful model FLOPs of all ranks together since elapsed_seconds was zero."""

    phase: str
    flops: float
    elapsed_seconds: float
    timestamp: float
    precision: str


def parse_record(line: str) -> ComputeRecord | None:
    if not line.startswith(PREFIX):
        return None
    try:
        value = json.loads(line[len(PREFIX) :])
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != FIELDS:
        return None
    try:
        phase, precision = _text(value["phase"], 80), _text(value["precision"], 20)
        flops, elapsed, timestamp = (
            _number(value[key]) for key in ("flops", "elapsed_seconds", "timestamp")
        )
    except (TypeError, ValueError, OverflowError):
        return None
    if flops < 0 or elapsed < 0 or iso(timestamp) is None:
        return None
    return ComputeRecord(phase, flops, elapsed, timestamp, precision)


def _text(value: Any, limit: int) -> str:
    if not isinstance(value, str) or not 0 < len(value) <= limit:
        raise ValueError
    value.encode()  # JSON may hold half a surrogate pair, which cannot be printed.
    return value


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError
    return float(value)


def job_compute(
    lines: Sequence[str],
    *,
    started_at: float,
    now: float,
    gpu_uuids: Sequence[str],
    gpu_count: int,
    gpu_models: Mapping[str, str],
    allows_sharing: bool,
) -> dict[str, Any] | None:
    """Describe the last valid record of one run, or None when it reports nothing.

    Every record is a running total, so records are never added together. That
    also makes repeated lines from several ranks harmless.
    """
    lines = [ANSI.sub("", line) for line in lines if PREFIX in line]
    lines = [line for line in lines if line.startswith(PREFIX)]
    if not lines:
        return None
    records = [
        record
        for line in lines
        if (record := parse_record(line)) is not None
        and started_at - 2 <= record.timestamp <= now + 5
        and record.elapsed_seconds <= record.timestamp - started_at + CLOCK_SLACK_SECONDS
    ]
    if not records:
        return {"issue": "invalid_record"}
    # A phase that has just begun has no rate yet, so keep the last one that does.
    record = next((r for r in reversed(records) if r.flops and r.elapsed_seconds), records[-1])
    result: dict[str, Any] = {
        "phase": record.phase,
        "observed_at": iso(record.timestamp),
        "elapsed_seconds": round(record.elapsed_seconds, 3),
        "precision": record.precision,
        "gpu_count": gpu_count,
    }
    if allows_sharing:
        result["allows_sharing"] = True
    if not record.flops or not record.elapsed_seconds:
        return {**result, "issue": "no_work_reported"}
    rate = record.flops / record.elapsed_seconds / 1e12
    if not math.isfinite(rate):
        return {"issue": "invalid_record"}
    result["tflops_per_second"] = _rounded(rate)
    result["tflops_per_second_per_gpu"] = _rounded(rate / gpu_count)

    # The UUID is the card's identity. An index may name different hardware later.
    models = [gpu_models.get(uuid) for uuid in gpu_uuids]
    known = [model for model in models if model]
    if len(known) != gpu_count:
        return {**result, "issue": "gpu_unknown"}
    result["gpu_models"] = sorted(set(known))
    peaks = [
        PEAK_TFLOPS.get(model.removeprefix("NVIDIA "), {}).get(record.precision) for model in known
    ]
    if None in peaks:
        return {**result, "issue": "peak_unknown"}
    # Cards the program left idle still count. They were allocated to this job.
    peak = sum(value for value in peaks if value is not None)
    result["peak_tflops"] = _rounded(peak)
    result["mfu_percent"] = _rounded(rate / peak * 100)
    if rate > peak:
        result["issue"] = "above_peak"
    return result


def _rounded(value: float) -> float:
    return float(f"{value:.4g}")
