"""Read the optional compute records a job writes to stdout, and derive FLOP/s and MFU.

GPUOps cannot measure model FLOPs. It only divides what the program reports.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gpuops.progress import ANSI, iso

PREFIX = "GPUOPS_COMPUTE "
FIELDS = {"phase", "flops", "elapsed_seconds", "timestamp", "precision"}
# A restored clock would average over time this run did not spend.
CLOCK_SLACK_SECONDS = 60
PRECISION_ALIASES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}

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
    """Used by log and health readers that only need to recognize a report."""
    if not line.startswith(PREFIX):
        return None
    parsed = _decode(line)
    return parsed if isinstance(parsed, ComputeRecord) else None


def _decode(line: str) -> ComputeRecord | str:
    """Report fixed failure codes, never the submitted JSON or its extra keys."""
    try:
        value = json.loads(line[len(PREFIX) :])
    except (ValueError, RecursionError):
        return "bad_json"
    if not isinstance(value, dict) or FIELDS - value.keys():
        return "missing_fields"
    if value.keys() - FIELDS:
        return "extra_fields"
    for key, limit in (("phase", 80), ("precision", 20)):
        text = value[key]
        if not isinstance(text, str) or not 0 < len(text) <= limit:
            return f"invalid_{key}"
        try:
            text.encode()
        except UnicodeError:
            return f"invalid_{key}"
    try:
        flops, elapsed, timestamp = (
            _number(value[key]) for key in ("flops", "elapsed_seconds", "timestamp")
        )
    except (TypeError, ValueError, OverflowError):
        return "invalid_number"
    if flops < 0 or elapsed < 0:
        return "negative_value"
    if iso(timestamp) is None:
        return "invalid_timestamp"
    precision = value["precision"].lower()
    return ComputeRecord(
        value["phase"], flops, elapsed, timestamp, PRECISION_ALIASES.get(precision, precision)
    )


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise TypeError
    return float(value)


def record_issue(record: ComputeRecord, started_at: float, now: float) -> str | None:
    """Validate the clock and throughput against this launch."""
    if record.timestamp < started_at - 2:
        return "before_start"
    if record.timestamp > now + 5:
        return "future_record"
    if record.elapsed_seconds > record.timestamp - started_at + CLOCK_SLACK_SECONDS:
        return "elapsed_exceeds_job_age"
    if record.elapsed_seconds and not math.isfinite(record.flops / record.elapsed_seconds):
        return "invalid_rate"
    return None


@dataclass
class _Phase:
    """Cumulative counters replace one another until a new measurement starts."""

    last: ComputeRecord
    prior_flops: float = 0
    prior_seconds: float = 0
    segments: int = 1

    def update(self, record: ComputeRecord) -> bool:
        previous = self.last
        if record == previous:
            return True
        # Emitters sometimes round both clocks. Allow a rounding gap at a handoff,
        # but never accept another copy spanning most of either interval.
        overlap = previous.timestamp - (record.timestamp - record.elapsed_seconds)
        if overlap <= 1.0 and overlap < min(previous.elapsed_seconds, record.elapsed_seconds) / 2:
            if not math.isfinite(self.prior_flops + previous.flops + record.flops):
                return False
            self.prior_flops += previous.flops
            self.prior_seconds += previous.elapsed_seconds
            self.segments += 1
        elif (
            record.timestamp < previous.timestamp
            or record.flops < previous.flops
            or record.elapsed_seconds < previous.elapsed_seconds
        ):
            # Overlapping, conflicting counters do not establish another segment.
            return False
        if not math.isfinite(self.prior_flops + record.flops):
            return False
        self.last = record
        return True


def job_compute(
    lines: Iterable[str],
    *,
    started_at: float,
    now: float,
    gpu_uuids: Sequence[str],
    gpu_count: int,
    gpu_models: Mapping[str, str],
    allows_sharing: bool,
    possibly_incomplete: bool = False,
) -> dict[str, Any] | None:
    """Keep the latest useful report and account for disjoint reporting segments."""
    phases: dict[tuple[str, str], _Phase] = {}
    latest: ComputeRecord | None = None
    rejected = 0
    last_issue = None
    for line in lines:
        if PREFIX not in line:
            continue
        line = ANSI.sub("", line)
        if not line.startswith(PREFIX):
            continue
        record = _decode(line)
        problem = record if isinstance(record, str) else record_issue(record, started_at, now)
        if problem:
            rejected += 1
            last_issue = problem
            continue
        assert isinstance(record, ComputeRecord)
        if not record.flops or not record.elapsed_seconds:
            if latest is None or not (latest.flops and latest.elapsed_seconds):
                latest = record
            continue
        latest = record
        key = (record.phase, record.precision)
        if key in phases:
            if not phases[key].update(record):
                possibly_incomplete = True
        else:
            phases[key] = _Phase(record)

    result: dict[str, Any] = {}
    if possibly_incomplete or rejected:
        result["possibly_incomplete"] = True
    if rejected:
        result.update(rejected_records=rejected, last_rejection=last_issue)
    if latest is None:
        if not rejected:
            return None
        return {**result, "issue": "invalid_record", "issue_detail": last_issue}

    result.update(
        phase=latest.phase,
        precision=latest.precision,
        observed_at=iso(latest.timestamp),
        elapsed_seconds=round(latest.elapsed_seconds, 3),
        flops=latest.flops,
        gpu_count=gpu_count,
    )
    if allows_sharing:
        result["allows_sharing"] = True
    if not phases:
        return {**result, "issue": "no_work_reported"}

    # Identify models by UUID, never by an index that may now hold a different card.
    models = [gpu_models[uuid] for uuid in gpu_uuids if gpu_models.get(uuid)]
    if len(models) == gpu_count:
        result["gpu_models"] = sorted(set(models))
    result.update(_rates(latest.flops, latest.elapsed_seconds, latest.precision, gpu_count, models))
    summaries = []
    # Compact views retain the tail, including recently resumed phases.
    for (name, precision), phase in sorted(phases.items(), key=lambda item: item[1].last.timestamp):
        flops = phase.prior_flops + phase.last.flops
        seconds = phase.prior_seconds + phase.last.elapsed_seconds
        summaries.append(
            {
                "phase": name,
                "precision": precision,
                "segments": phase.segments,
                "flops": flops,
                "elapsed_seconds": round(seconds, 3),
                **_rates(flops, seconds, precision, gpu_count, models),
            }
        )
    result["phases"] = summaries
    return result


def _rates(
    flops: float, seconds: float, precision: str, gpu_count: int, models: list[str]
) -> dict[str, Any]:
    rate = flops / seconds / 1e12
    result: dict[str, Any] = {
        "tflops_per_second": _rounded(rate),
        "tflops_per_second_per_gpu": _rounded(rate / gpu_count),
    }
    if len(models) != gpu_count:
        return {**result, "issue": "gpu_unknown"}
    return {**result, **_peak(rate, precision, models)}


def _peak(rate: float, precision: str, models: list[str]) -> dict[str, Any]:
    cards = [PEAK_TFLOPS.get(model.removeprefix("NVIDIA "), {}) for model in models]
    if not all(precision in card for card in cards):
        reason = "unknown_model" if not all(cards) else "unknown_precision"
        return {"issue": "peak_unknown", "issue_detail": reason}
    # Idle allocated cards count too. Sharing permission never scales the denominator.
    peak = sum(card[precision] for card in cards)
    result: dict[str, Any] = {"peak_tflops": _rounded(peak)}
    result["mfu_percent"] = _rounded(rate / peak * 100)
    if rate > peak:
        result["issue"] = "above_peak"
    return result


def restore_peaks(
    compute: dict[str, Any], gpu_uuids: Sequence[str], gpu_models: Mapping[str, str]
) -> None:
    """Complete a saved report when the original devices are visible again."""
    models = [gpu_models[uuid] for uuid in gpu_uuids if gpu_models.get(uuid)]
    if len(models) != compute.get("gpu_count"):
        return
    compute["gpu_models"] = sorted(set(models))
    for row in (compute, *compute.get("phases", [])):
        if row.get("issue") == "gpu_unknown":
            row.pop("issue")
            row.update(_peak(row["tflops_per_second"], row["precision"], models))


def _rounded(value: float) -> float:
    return float(f"{value:.4g}")
