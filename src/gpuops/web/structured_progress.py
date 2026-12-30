"""Describe explicit GPUOps progress records for the Web console."""

from __future__ import annotations

from gpuops.progress import Outcome, assess, iso

_REASONS: dict[Outcome, str] = {
    "invalid_sample_time": "结构化进度的采样时间无效",
    "invalid_record": "最新 GPUOps 结构化进度记录无效",
    "before_start": "结构化进度记录早于当前进程，无法确认属于本次训练",
    "future_record": "结构化进度记录时间异常",
    "unknown_total": "当前阶段总量未知，无法估计完成时间",
    "complete": "当前阶段已完成，等待进程结束或下一阶段",
    "stale": "结构化进度已超过 10 分钟未更新",
    "too_few_reports": "结构化进度样本不足，至少需要两次递增报告",
    "invalid_rate": "当前进度数值无法用于估时",
    "overdue": "已超过结构化进度推算时间，等待新进度",
}


def estimate(
    content: str, *, path: str, started_at: float, sampled_at: float, now: float
) -> dict | None:
    """Return ``None`` only when the log contains no explicit progress prefix."""
    found = assess(content.splitlines(), started_at=started_at, sampled_at=sampled_at, now=now)
    if found is None:
        return None
    record = found.record
    training = record is not None and record.phase.lower() in {"train", "training"}
    result: dict[str, object] = {
        "label": "未知",
        "source_kind": "logs",
        "format": "gpuops_progress",
        "end_at": None,
        "confidence": "unknown",
        "scope": "training" if training else "phase",
        "basis": "GPUOps 结构化进度记录",
        "source": path,
        "sampled_at": iso(now if found.outcome == "invalid_sample_time" else sampled_at),
    }
    if record is not None:
        total = "?" if record.total is None else record.total
        result["basis"] = f"{record.phase} {record.current}/{total}"
        result["progress"] = {
            "phase": record.phase,
            "current": record.current,
            "total": record.total,
        }
        result["observed_at"] = iso(record.timestamp)
    if found.end is None:
        result["reason"] = _REASONS[found.outcome]
        return result
    return {
        **result,
        "label": "日志估计" if training else "阶段估计",
        "end_at": iso(found.end),
        "confidence": "low",
        "basis": f"{result['basis']} · 近期约 {found.seconds_per_unit:.2f} 秒/单位",
        "reason": ("当前训练估计，不包含后续任务" if training else "仅当前阶段，总训练时长未知"),
    }
