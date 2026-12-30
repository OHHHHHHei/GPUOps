"""Public registration document: generic execution references and follow-up intent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import (
    Field,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from gpuops.antigravity_delivery import AntigravityAgentAPI
from gpuops.followup_delivery import ORCA_CHAT, adapter_session_id
from gpuops.models import StrictModel
from gpuops.watch import JobReference

_SESSION_ENV = {
    "codex-desktop": "CODEX_THREAD_ID",
    "claude-desktop": "CLAUDE_CODE_SESSION_ID",
    "antigravity": "ANTIGRAVITY_CONVERSATION_ID",
}


class FollowupTarget(StrictModel):
    harness: str | None = None
    session_id: str | None = None
    workspace: str | None = None


class FollowupRequest(StrictModel):
    api_version: Literal["gpuops.followup/v1"] = "gpuops.followup/v1"
    name: str | None = Field(default=None, min_length=1)
    jobs: list[JobReference] = Field(default_factory=list)
    batch_id: str | None = Field(default=None, min_length=1)
    target: FollowupTarget = Field(default_factory=FollowupTarget)
    mode: Literal["per_job", "all_terminal"] = "all_terminal"
    action: str = ""
    context: dict[str, str] = Field(default_factory=dict)
    resume: bool = True
    notify: Literal["none", "terminal", "analysis_complete"] = "none"

    @field_validator("context", "target", mode="wrap")
    @classmethod
    def validate_options(
        cls, value: object, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
    ) -> dict[str, str] | FollowupTarget:
        try:
            return handler(value)
        except ValidationError:
            # Nested validation locations can contain private, user-supplied keys.
            if info.field_name == "target":
                raise ValueError(
                    "use only harness, session_id and workspace with string or null values"
                ) from None
            raise ValueError("use an object with string keys and string values") from None

    @model_validator(mode="after")
    def require_followup_action(self) -> FollowupRequest:
        if bool(self.jobs) == bool(self.batch_id):
            raise ValueError("provide either jobs or a local batch_id")
        if self.resume and not self.action.strip():
            raise ValueError("resuming a session requires an action")
        if not self.resume and self.notify == "analysis_complete":
            raise ValueError("analysis_complete notification requires session continuation")
        return self


def _environment_session(harness: str) -> str | None:
    if harness == ORCA_CHAT:
        if os.environ.get("ORCA_STRUCTURED_SESSION") != "1":
            return None
        session_id = os.environ.get("ORCA_AGENT_SESSION_ID")
        return _registration_session(harness, session_id) if session_id else None
    if harness == "claude-desktop" and os.environ.get("CLAUDE_CODE_ENTRYPOINT") != "claude-desktop":
        return None
    variable = _SESSION_ENV.get(harness)
    return (os.environ.get(variable) or None) if variable else None


def current_sessions() -> list[tuple[str, str]]:
    """Default registration target first, followed by any prior nested targets."""
    orca = _environment_session(ORCA_CHAT)
    if not orca and os.environ.get("ORCA_STRUCTURED_SESSION") == "1":
        raise ValueError("follow-up is unbound: missing ORCA_AGENT_SESSION_ID in Orca chat")
    candidates = [
        (harness, session_id)
        for harness in _SESSION_ENV
        if (session_id := _environment_session(harness)) is not None
    ]
    if orca:
        # Old registrations may still be bound to the inner provider.
        return [(ORCA_CHAT, orca), *candidates]
    if len(candidates) > 1:
        names = ", ".join(harness for harness, _ in candidates)
        raise ValueError(f"follow-up is unbound: ambiguous chat origin ({names}); specify harness")
    return candidates


def detect_origin() -> tuple[str, str] | None:
    sessions = current_sessions()
    return sessions[0] if sessions else None


def _registration_session(harness: str, session_id: str) -> str:
    if harness in {"codex-desktop", ORCA_CHAT} and session_id:
        try:
            return str(UUID(adapter_session_id(harness, session_id)))
        except ValueError:
            if harness == ORCA_CHAT:
                raise ValueError("follow-up is unbound: Orca session_id must be a UUID") from None
            raise ValueError("Codex session_id must be a UUID") from None
    return session_id


def resolve_target(target: FollowupTarget, *, resume: bool = True) -> tuple[str, str, str]:
    harness = target.harness or None
    current_session = None
    if resume:
        if harness is None:
            origin = detect_origin()
            if origin is None:
                raise ValueError(
                    "follow-up is unbound: open the original chat or provide harness and session_id"
                )
            harness, current_session = origin
        else:
            current_session = _environment_session(harness)
    harness = harness or "codex-desktop"
    session_id = _registration_session(harness, target.session_id or current_session or "")
    if resume and not session_id:
        raise ValueError(f"follow-up is unbound: provide the original {harness} session_id")
    if current_session and session_id != _registration_session(harness, current_session):
        raise ValueError(
            f"follow-up is unbound: session_id conflicts with the current {harness} chat"
        )
    if resume and harness == "antigravity":
        workspace = AntigravityAgentAPI().resolve_workspace(session_id, target.workspace)
    else:
        workspace = Path(target.workspace or Path.cwd()).expanduser().resolve(strict=True)
        if not workspace.is_dir():
            raise ValueError("workspace must be a project directory")
    return harness, session_id, str(workspace)


def validate_receipt_session(
    harness: str, saved_session: str, explicit_session: str | None = None
) -> None:
    current_session = _environment_session(harness)
    saved_session = adapter_session_id(harness, saved_session)
    if explicit_session is not None:
        explicit_session = adapter_session_id(harness, explicit_session)
    original = (
        "original Codex chat" if harness == "codex-desktop" else f"original {harness} session"
    )
    if current_session is not None and current_session != saved_session:
        raise ValueError(f"use the {original}; the current session differs")
    supplied_session = explicit_session if explicit_session is not None else current_session
    if not saved_session or supplied_session != saved_session:
        raise ValueError(f"use the {original} or provide its ID with --session")
