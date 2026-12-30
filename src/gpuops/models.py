from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    SerializerFunctionWrapHandler,
    WithJsonSchema,
    field_validator,
    model_serializer,
    model_validator,
)

from gpuops.contracts import RunId


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


_DURATION_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)([sSmMhHdD])")


def parse_duration(value: Any) -> timedelta:
    if isinstance(value, timedelta):
        duration = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        duration = timedelta(seconds=float(value))
    elif isinstance(value, str):
        match = _DURATION_RE.fullmatch(value.strip())
        if not match:
            raise ValueError("duration must use a suffix such as 30m, 4h, or 2d")
        number = float(match[1])
        multiplier = {"s": 1, "m": 60, "h": 3600, "d": 86400}[match[2].lower()]
        duration = timedelta(seconds=number * multiplier)
    else:
        raise ValueError("duration must be seconds, a timedelta, or a suffixed string")
    if duration.total_seconds() <= 0:
        raise ValueError("duration must be positive")
    return duration


Duration = Annotated[
    timedelta,
    BeforeValidator(parse_duration),
    WithJsonSchema(
        {
            "anyOf": [
                {"type": "number", "exclusiveMinimum": 0},
                {
                    "type": "string",
                    "pattern": rf"^\s*(?=[0.]*[1-9]){_DURATION_RE.pattern}\s*$",
                    "examples": ["30m", "4h"],
                },
            ],
        },
        mode="validation",
    ),
    PlainSerializer(lambda value: int(value.total_seconds()), return_type=int),
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Priority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


PRIORITY_ORDER: dict[Priority, int] = {
    Priority.URGENT: 0,
    Priority.HIGH: 1,
    Priority.NORMAL: 2,
    Priority.LOW: 3,
}

DEFAULT_GPU_MEMORY_HEADROOM_MIB = 1024
JOB_EMAIL_POLICY_KEY = "gpuops.email"
JOB_EMAIL_POLICIES = frozenset({"default", "off"})


class JobStatus(str, Enum):
    QUEUED = "queued"
    LEASED = "leased"
    STARTING = "starting"
    RUNNING = "running"
    CANCEL_REQUESTED = "cancel_requested"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {self.SUCCEEDED, self.FAILED, self.CANCELLED}


ACTIVE_JOB_STATUSES = {status for status in JobStatus if not status.terminal}


class OutputDiskRequest(StrictModel):
    directory: str
    min_free_mib: int = Field(gt=0, strict=True)

    @field_validator("directory")
    @classmethod
    def absolute_directory(cls, value: str) -> str:
        if "\x00" in value or not PurePosixPath(value).is_absolute():
            raise ValueError("output_disk.directory must be an absolute POSIX path")
        return value


class OutputDiskStatus(OutputDiskRequest):
    status: Literal["ready", "low", "unavailable"]
    required_mib: int
    free_bytes: int | None
    error: str | None = None


class ResourceRequest(StrictModel):
    host: str = "auto"
    gpu_count: int = Field(default=1, ge=1)
    gpus: list[int] | None = None
    memory_mib: int = Field(default=DEFAULT_GPU_MEMORY_HEADROOM_MIB, ge=0)
    exclusive: bool = True
    output_disk: OutputDiskRequest | None = None

    @model_validator(mode="before")
    @classmethod
    def infer_exact_gpu_count(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or "gpu_count" in value:
            return value
        gpus = value.get("gpus")
        if isinstance(gpus, list) and gpus:
            return {**value, "gpu_count": len(gpus)}
        return value

    @field_validator("host")
    @classmethod
    def validate_host(cls, value: str) -> str:
        value = value.strip()
        if not value or any(character.isspace() for character in value):
            raise ValueError("host must be 'auto' or a non-empty server identifier")
        return value

    @field_validator("gpus")
    @classmethod
    def validate_gpus(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("gpus cannot be empty; omit it for automatic allocation")
        if any(index < 0 for index in value):
            raise ValueError("GPU indices must be non-negative")
        if len(set(value)) != len(value):
            raise ValueError("GPU indices must be unique")
        return sorted(value)

    @model_validator(mode="after")
    def exact_count_matches(self) -> ResourceRequest:
        if not self.exclusive and self.memory_mib == 0:
            raise ValueError("shared GPU jobs require a positive memory_mib per GPU")
        if self.gpus is not None and len(self.gpus) != self.gpu_count:
            raise ValueError("gpu_count must equal the number of exact gpus")
        return self


class RuntimeSpec(StrictModel):
    environment: dict[str, str] = Field(default_factory=dict)
    conda_environment: str | None = None

    @field_validator("environment")
    @classmethod
    def validate_environment(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) for key in value):
            raise ValueError("environment variable names must match [A-Za-z_][A-Za-z0-9_]*")
        return value


class ScheduleSpec(StrictModel):
    priority: Priority = Priority.NORMAL
    expected_duration: Duration | None = None
    not_before: datetime | None = None
    deadline: datetime | None = None

    @field_validator("not_before", "deadline")
    @classmethod
    def require_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("schedule timestamps must include a timezone")
        return value

    @model_validator(mode="after")
    def validate_window(self) -> ScheduleSpec:
        if self.not_before and self.deadline and self.not_before >= self.deadline:
            raise ValueError("not_before must be earlier than deadline")
        return self


class JobSpec(StrictModel):
    api_version: Literal["gpuops/v1"] = "gpuops/v1"
    id: str = Field(min_length=1, max_length=96, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    project: str = Field(min_length=1, max_length=96)
    command: list[str] = Field(min_length=1)
    working_directory: str
    resources: ResourceRequest = Field(default_factory=ResourceRequest)
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    schedule: ScheduleSpec = Field(default_factory=ScheduleSpec)
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("metadata")
    @classmethod
    def normalize_email_policy(cls, value: dict[str, str]) -> dict[str, str]:
        # Explicit default and omission must have the same retry identity.
        if value.get(JOB_EMAIL_POLICY_KEY) == "default":
            value.pop(JOB_EMAIL_POLICY_KEY)
        return value

    @field_validator("command")
    @classmethod
    def validate_command(cls, value: list[str]) -> list[str]:
        if any(not isinstance(argument, str) or "\x00" in argument for argument in value):
            raise ValueError("command arguments must be strings without NUL bytes")
        if not value[0].strip():
            raise ValueError("command executable cannot be empty")
        return value

    @field_validator("working_directory")
    @classmethod
    def absolute_working_directory(cls, value: str) -> str:
        if "\x00" in value or not PurePosixPath(value).is_absolute():
            raise ValueError("working_directory must be an absolute POSIX path")
        return value


WORKLOADS = ("training", "evaluation", "inference", "other")


def experiment_fields(spec: JobSpec) -> dict[str, str]:
    fields: dict[str, str] = {
        key: spec.metadata[key]
        for key in ("purpose", "variant", "seed", "result_path")
        if key in spec.metadata
    }
    if (workload := spec.metadata.get("workload")) in WORKLOADS:
        fields["workload"] = workload
    if batch_id := spec.metadata.get("gpuops.batch_id"):
        fields["batch_id"] = batch_id
    if revision := spec.metadata.get("revision"):
        fields["code_revision"] = revision
    return fields


class UnsupportedSubmissionOptions(ValueError):
    code = "unsupported_option"

    def __init__(self, key: str, allowed: tuple[str, ...]) -> None:
        self.key = key
        self.allowed = allowed
        super().__init__(f"metadata.{key} must be one of {', '.join(allowed)}")


def validate_new_submission(spec: JobSpec) -> None:
    """Reject parsed options that the current submission path cannot honor."""

    if "workload" in spec.metadata and spec.metadata["workload"] not in WORKLOADS:
        raise UnsupportedSubmissionOptions("workload", WORKLOADS)
    email_policy = spec.metadata.get(JOB_EMAIL_POLICY_KEY, "default")
    if email_policy not in JOB_EMAIL_POLICIES:
        raise UnsupportedSubmissionOptions(JOB_EMAIL_POLICY_KEY, tuple(sorted(JOB_EMAIL_POLICIES)))


class Allocation(StrictModel):
    server_id: str
    gpu_indices: list[int] = Field(min_length=1)
    gpu_uuids: dict[int, str] = Field(default_factory=dict)
    worker_id: str
    lease_token: str
    leased_at: datetime
    lease_expires_at: datetime

    @field_validator("gpu_indices")
    @classmethod
    def unique_gpu_indices(cls, value: list[int]) -> list[int]:
        if len(value) != len(set(value)) or any(index < 0 for index in value):
            raise ValueError("allocated GPU indices must be unique and non-negative")
        return sorted(value)

    @model_validator(mode="after")
    def expiry_after_lease(self) -> Allocation:
        if self.gpu_uuids and (
            set(self.gpu_uuids) != set(self.gpu_indices)
            or len(set(self.gpu_uuids.values())) != len(self.gpu_indices)
            or any(not value.strip() for value in self.gpu_uuids.values())
        ):
            raise ValueError("allocated GPU UUIDs must uniquely identify each allocated index")
        if self.lease_expires_at <= self.leased_at:
            raise ValueError("lease expiry must be after lease creation")
        return self


class LaunchInfo(StrictModel):
    pid: int = Field(gt=0)
    started_at: datetime
    external_id: str | None = None
    start_ticks: int | None = Field(default=None, ge=0)
    boot_id: str | None = None


class JobRecord(StrictModel):
    run_id: RunId
    spec: JobSpec
    output_disk_at_submission: OutputDiskStatus | None = None
    status: JobStatus = JobStatus.QUEUED
    revision: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    allocation: Allocation | None = None
    launch: LaunchInfo | None = None
    finished_at: datetime | None = None
    failure_reason: str | None = None
    cancel_requested_at: datetime | None = None
    cancel_reason: str | None = None
    # Only observed terminal outcomes; historical records retain unknown values.
    exit_code: int | None = Field(default=None, strict=True)
    launch_error: str | None = None
    console_incomplete: bool = False

    @model_serializer(mode="wrap", when_used="json")
    def serialize_record(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Also covers records nested in journals and follow-ups. Older strict
        # readers reject unknown keys even when their values are null.
        data: dict[str, Any] = handler(self)
        if self.cancel_requested_at is None:
            data.pop("cancel_requested_at", None)
        if self.cancel_reason is None:
            data.pop("cancel_reason", None)
        return data

    def cancellation_fields(self) -> dict[str, str]:
        """Keep cancellation evidence out of unrelated job and event summaries."""
        if self.cancel_requested_at is None:
            return {}
        return self.model_dump(mode="json", include={"cancel_requested_at", "cancel_reason"})

    @model_validator(mode="after")
    def state_invariants(self) -> JobRecord:
        allocated_states = {
            JobStatus.LEASED,
            JobStatus.STARTING,
            JobStatus.RUNNING,
            JobStatus.CANCEL_REQUESTED,
        }
        if self.status in allocated_states and self.allocation is None:
            raise ValueError(f"{self.status} jobs require an allocation")
        if self.status == JobStatus.RUNNING and self.launch is None:
            raise ValueError(f"{self.status} jobs require launch information")
        if self.status.terminal and self.finished_at is None:
            raise ValueError("terminal jobs require finished_at")
        if not self.status.terminal and (
            self.exit_code is not None or self.launch_error is not None or self.console_incomplete
        ):
            raise ValueError("execution results require a terminal job")
        return self


class JobSummary(StrictModel):
    """Small queue projection suitable for frequent list and history reads."""

    run_id: RunId
    name: str
    project: str
    status: JobStatus
    priority: Priority
    gpus: list[int]
    requested_gpus: list[int] | None
    allocated_gpus: list[int]
    gpu_uuids: dict[int, str]
    exclusive: bool
    memory_mib: int
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    expected_duration: Duration | None

    @classmethod
    def from_record(cls, record: JobRecord) -> JobSummary:
        resources = record.spec.resources
        allocated_gpus = record.allocation.gpu_indices if record.allocation else []
        return cls(
            run_id=record.run_id,
            name=record.spec.metadata.get("name") or record.spec.id,
            project=record.spec.project,
            status=record.status,
            priority=record.spec.schedule.priority,
            gpus=allocated_gpus or resources.gpus or [],
            requested_gpus=resources.gpus,
            allocated_gpus=allocated_gpus,
            gpu_uuids=record.allocation.gpu_uuids if record.allocation else {},
            exclusive=resources.exclusive,
            memory_mib=resources.memory_mib,
            created_at=record.created_at,
            started_at=record.launch.started_at if record.launch is not None else None,
            finished_at=record.finished_at,
            expected_duration=record.spec.schedule.expected_duration,
        )
