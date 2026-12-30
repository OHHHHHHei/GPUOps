"""Run time for recap, independent of when the Worker noticed a job's exit."""

from datetime import datetime
from pathlib import Path

from gpuops.models import JobRecord
from gpuops.worker import supervisor_records as records


def supervisor_exit(record: JobRecord, runs_directory: Path, now: datetime) -> datetime | None:
    """Return only evidence from this launch, independent of queue reconciliation."""
    launch = record.launch
    if not launch or not launch.external_id:
        return None

    try:
        data = records.read_optional_json(runs_directory / record.run_id / "result.json")
        if data is None:
            return None
        result = records.SupervisorResult.from_dict(data)
        if result.run_id != record.run_id or result.launch_token != launch.external_id:
            return None
        end = records.parse_aware_datetime(result.finished_at.replace("Z", "+00:00"), "finished_at")
        if launch.started_at <= end <= (record.finished_at or now):
            return end
    except (records.SupervisorError, KeyError, TypeError, ValueError, OverflowError):
        # Legacy or unreadable results leave the queue's observation time intact.
        pass
    return None
