"""Public registration, delivery, receipt and completion across module boundaries."""

import json
import subprocess
import sys
from datetime import timedelta
from unittest.mock import AsyncMock, Mock

import pytest

from gpuops.cli import main
from gpuops.followups import Followup, FollowupStore, completion_message
from gpuops.models import JobRecord, JobSpec, JobStatus, utc_now


@pytest.fixture
def client(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_THREAD_ID", "00000000-0000-4000-8000-000000000001")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("gpuops.followup_commands.prepare_delivery", Mock())
    monkeypatch.setattr("gpuops.background._launchctl", Mock(return_value=False))
    smtp = tmp_path / "smtp.json"
    smtp.write_text(
        json.dumps(
            {
                "host": "smtp.example.com",
                "sender": "gpuops@example.com",
                "recipient": "researcher@example.com",
            }
        )
    )

    def command(*args, code=0):
        assert main(["followup", *args, "--json"]) == code
        return json.loads(capsys.readouterr().out)

    command("configure", "--email-config", str(smtp))
    return command


def job(run_id, status):
    return JobRecord(
        run_id=run_id,
        spec=JobSpec(id=run_id, project="tests", command=["true"], working_directory="/research"),
        status=status,
        finished_at=utc_now() if status.terminal else None,
    )


@pytest.mark.parametrize(
    ("field", "value", "hint"),
    [
        ("context", "compare", "string keys and string values"),
        ("context", {"private-label": ["secret"]}, "string keys and string values"),
        ("context", {"x": {"y": 1}}, "string keys and string values"),
        ("target", {"private-label": "secret"}, "harness, session_id and workspace"),
    ],
)
def test_invalid_registration_options_hide_fields(client, tmp_path, field, value, hint):
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "jobs": [{"run_id": "a", "server_id": "gpu01"}],
                "action": "Compare.",
                field: value,
            }
        )
    )
    failure = client("register", str(request), code=1)
    assert not failure["ok"] and failure["error_code"] == "invalid_state"
    assert field in failure["error"] and hint in failure["error"]
    assert "private-label" not in failure["error"] and "secret" not in failure["error"]
    assert client("list")["total"] == 0
    fixed = client("register", "--run-id", "a", "--server", "gpu01", "--action", "Compare.")
    assert fixed["job_count"] == 1 and client("list")["total"] == 1


def test_receipt_lookup_before_delivery_and_on_invalid_data_keeps_private_fields_out(
    client, tmp_path
):
    event_id = "00000000-0000-4000-8000-000000000002"
    views = [[], ["--receipt-only"], ["--context-only"], ["--full"]]
    for flags in views:
        missing = client("show", event_id, *flags, code=1)
        assert missing["error_code"] == "io_error" and "group" in missing["error"]
        assert str(tmp_path) not in missing["error"]
    records = tmp_path / ".local/state/gpuops/followups/records"
    records.mkdir(parents=True, exist_ok=True)
    (records / f"{event_id}.json").write_text('{"context":{"private-label":["secret"]}}')
    for flags in views:
        invalid = client("show", event_id, *flags, code=1)
        assert invalid["error_code"] == "invalid_state" and "private-label" not in invalid["error"]
    for flag in ("--context-only", "--full"):
        assert client("show", event_id, "--receipt-only", flag, code=2)["ok"] is False


def test_group_show_marks_unreadable_event_without_leaking_its_contents(client, tmp_path):
    group = client("register", "--run-id", "a", "--server", "gpu01")
    event_id = group["events"][0]["id"]
    record = tmp_path / ".local/state/gpuops/followups/records" / f"{event_id}.json"
    record.write_text('{"context":{"private-label":["secret-value"]}}')
    error = client("show", event_id, code=1)["error"]
    for flags in ([], ["--full"], ["--receipt-only"], ["--context-only"]):
        result = client("show", group["id"], *flags)
        text = json.dumps(result)
        assert "private-label" not in text and "secret-value" not in text
        if flags == ["--receipt-only"]:
            assert result["has_errors"] and result["event_counts"] == {"invalid": 1}
        elif flags != ["--context-only"]:
            (event,) = result["events"]
            assert event["id"] == event_id and event["status"] == "invalid"
            assert event["error"] == error
    listing = client("list", "--full")
    assert listing["invalid_records"] == [{"path": str(record), "error": error}]
    assert listing["groups"][0]["events"][0]["error"] == error


def test_message_can_be_acknowledged_before_the_sender_records_delivery(client, tmp_path):
    event = Followup(
        run_id="a",
        server_id="gpu01",
        ssh_host="host",
        thread_id="00000000-0000-4000-8000-000000000001",
        workspace=str(tmp_path),
        action="Compare.",
        status="sending",
    )
    FollowupStore(tmp_path / ".local/state/gpuops/followups/records").save(event)
    assert client("show", event.id, "--receipt-only")["status"] == "sending"
    assert client("acknowledge", event.id)["first_receipt"] is True
    assert client("acknowledge", event.id)["first_receipt"] is False


@pytest.mark.parametrize("mode", ["all_terminal", "per_job"])
def test_receipt_keeps_trigger_and_exceptions_without_replaying_a_large_group(
    client, tmp_path, mode
):
    rows = [
        dict(server_id="gpu01", run_id=f"run-{i}", status="succeeded", exit_code=0)
        for i in range(100)
    ]
    rows[-3]["console_incomplete"] = True
    rows[-2]["observation"] = {"result": {"status": "missing", "path": "/scores"}}
    rows[-1].update(
        status="cancelled",
        exit_code=None,
        cancel_reason="new baseline",
        cancel_requested_at="2026-12-01T14:00:00Z",
    )
    event = Followup(
        run_id="run-99",
        server_id="gpu01",
        ssh_host="host",
        thread_id="00000000-0000-4000-8000-000000000001",
        workspace=str(tmp_path),
        mode=mode,
        status="queued",
        action="Report only. " * 50,
        context={"notes": "long context " * 1000},
        outcomes=rows,
    )
    event.message = completion_message(event)
    FollowupStore(tmp_path / ".local/state/gpuops/followups/records").save(event)
    # A read must never claim the first receipt or replay an analysis action.
    before = client("show", event.id, "--receipt-only")
    assert before == {
        "ok": True,
        "id": event.id,
        "status": "queued",
        "received_at": None,
        "needs_user": False,
    }
    first = client("acknowledge", event.id)
    assert first["first_receipt"] is True
    assert b'"first_receipt":true' in json.dumps(first, separators=(",", ":")).encode()[:300]
    received = client("show", event.id, "--receipt-only")
    assert received["status"] == "received" and received["received_at"]
    assert len(json.dumps(received)) < 200
    assert client("acknowledge", event.id)["first_receipt"] is False
    assert first["action"] == event.action
    assert "long context" not in json.dumps(first) and "long context" not in event.message
    assert first["outcomes"][0] == rows[-1]
    if mode == "all_terminal":
        assert first["counts"] == {"succeeded": 99, "cancelled": 1}
        assert first["omitted_outcomes"] == 97
        assert first["details_command"] == f"gpuops followup show {event.id} --json"
        assert first["outcomes"][1:] == rows[-3:-1]
    else:
        assert len(first["outcomes"]) == 1 and "omitted_outcomes" not in first
    recovered = client("show", event.id)
    assert recovered["status"] == "received" and "first_receipt" not in recovered
    assert recovered["action"] == event.action and recovered["context"] == event.context
    assert recovered["outcomes"] == rows


def test_cross_server_group_through_external_adapter_and_post_analysis_email(
    client, tmp_path, monkeypatch
):
    # A real subprocess spools once, loses its first receipt, then acknowledges the same ID.
    adapter = tmp_path / "adapter.py"
    adapter.write_text("""import json, pathlib, sys
event = json.load(sys.stdin)
path = pathlib.Path(event["event_id"] + ".accepted.json")
if not path.exists():
    path.write_text(json.dumps(event))
    sys.exit(7)
print(json.dumps({"api_version": "gpuops.delivery/v1", "event_id": event["event_id"],
                  "accepted": True, "receipt": str(path)}))
""")
    config = tmp_path / "adapter.json"
    config.write_text(json.dumps({"command": [sys.executable, str(adapter)], "idempotent": True}))
    client("adapter", "test-harness", str(config))
    assert client("capabilities")["codex_unloaded_session_wakeup"] is False
    assert "jobs" in client("schema")["schema"]["properties"]
    request = tmp_path / "followup.json"
    request.write_text(
        json.dumps(
            {
                "jobs": [
                    {"run_id": "a", "server_id": "gpu01"},
                    {"run_id": "b", "server_id": "gpu02"},
                    {"run_id": "c", "server_id": "gpu02"},
                ],
                "target": {"harness": "test-harness", "session_id": "original-session"},
                "action": "Compare saved results",
                "context": {"question": "Compare variants"},
                "notify": "analysis_complete",
            }
        )
    )
    registered = client("register", str(request))
    assert client("register", str(request))["id"] == registered["id"]
    pending = client("show", registered["id"], "--receipt-only")
    assert pending["job_count"] == 3 and pending["event_counts"] == {"pending": 1}
    assert not {"members", "events", "thread_id", "context", "action"} & pending.keys()
    event_id = registered["events"][0]["id"]
    remaining = {
        "a": iter([JobStatus.SUCCEEDED]),
        "b": iter([JobStatus.QUEUED, JobStatus.FAILED]),
        "c": iter([JobStatus.CANCELLED]),
    }

    async def batch(target, ids):
        return {
            "server_id": target.server_id,
            "worker": {},
            "jobs": {
                run_id: job(run_id, next(remaining[run_id])).model_dump(mode="json")
                for run_id in ids
            },
        }

    watch = AsyncMock(side_effect=batch)
    monkeypatch.setattr("gpuops.background.SshWorkerTransport", lambda **_: Mock(watch=watch))
    email = Mock(side_effect=[OSError("SMTP offline"), None])
    monkeypatch.setattr("gpuops.followup_delivery.send_mail", email)

    client("check")
    assert client("show", registered["id"])["all_terminal"] is False
    assert not list(tmp_path.glob("*.accepted.json"))
    client("check")
    assert client("show", event_id)["status"] == "delivery_unknown"
    assert client("show", event_id, "--receipt-only")["has_errors"]
    client("check")
    queued = client("show", event_id)
    assert queued["status"] == "queued" and queued["received_at"] is None
    email.assert_not_called()
    [accepted] = tmp_path.glob("*.accepted.json")
    envelope = json.loads(accepted.read_text())
    assert envelope["event_id"] == event_id and envelope["trigger_job"] is None
    assert envelope["target"]["session_id"] == "original-session"
    assert [row["status"] for row in envelope["jobs"]] == ["succeeded", "failed", "cancelled"]
    assert envelope["context"] == {"question": "Compare variants"}
    assert f"acknowledge {event_id} --session original-session --json" in envelope["message"]
    assert envelope["action"] not in envelope["message"]
    assert "Compare variants" not in envelope["message"]
    assert client("acknowledge", event_id, "--session", "wrong", code=1)["ok"] is False
    received = client("acknowledge", event_id, "--session", "original-session")
    assert received["status"] == "received" and received["first_receipt"] is True
    assert received["action"] == queued["action"] == envelope["action"]
    assert received["workspace"] == str(tmp_path)
    assert received["details_command"] == f"gpuops followup show {event_id} --context-only --json"
    for identifier in (event_id, registered["id"]):
        assert client("show", identifier, "--context-only") == {
            "ok": True,
            "context": envelope["context"],
        }
    assert "context" not in received and queued["context"] == envelope["context"]
    assert f"complete {event_id} --session original-session" in received["complete_command"]
    assert [row["status"] for row in received["outcomes"]] == ["succeeded", "failed", "cancelled"]
    assert (
        client("acknowledge", event_id, "--session", "original-session")["first_receipt"] is False
    )
    client("complete", event_id, "--session", "original-session", "--summary", " ", code=1)
    client(
        "complete",
        event_id,
        "--session",
        "original-session",
        "--summary",
        "A succeeded; B failed; C cancelled.",
    )
    client("check")
    failed_mail = client("show", event_id)
    assert failed_mail["status"] == "completed" and failed_mail["email_error"] == "SMTP offline"
    assert failed_mail["summary"] == "A succeeded; B failed; C cancelled."
    brief = client("show", event_id, "--receipt-only")
    assert brief["status"] == "completed" and brief["has_errors"]
    assert not {"summary", "email_error", "first_receipt"} & brief.keys()
    complete = client("show", registered["id"], "--receipt-only")
    assert complete["event_counts"] == {"completed": 1} and complete["has_errors"]
    client("check")
    assert email.call_count == 1  # still inside the retry delay
    retry_at = utc_now() + timedelta(minutes=2)
    monkeypatch.setattr("gpuops.followups.utc_now", lambda: retry_at)
    client("check")
    assert client("show", event_id)["email_sent_at"] is not None
    assert client("show", registered["id"])["status"] == "analysis_complete"
    again = client("acknowledge", event_id, "--session", "original-session")
    assert not again["first_receipt"] and again["status"] == "completed"
    assert again["summary"] == "A succeeded; B failed; C cancelled."
    assert not {"job", "message", "context", "outcomes", "action"} & again.keys()
    assert len(json.dumps(again)) < 500
    full = client("acknowledge", event_id, "--session", "original-session", "--full")
    assert full["first_receipt"] is False and full["context"] == envelope["context"]
    assert full["outcomes"] == envelope["jobs"]
    assert watch.await_count == 3 and email.call_count == 2
    assert "A succeeded; B failed; C cancelled." in email.call_args.args[1].get_content()


@pytest.mark.parametrize("resume", [True, False])
def test_terminal_email_failure_does_not_block_model_or_repeat_accepted_delivery(
    client, tmp_path, monkeypatch, resume
):
    request = tmp_path / "followup.json"
    request.write_text(
        json.dumps(
            {
                "jobs": [{"run_id": "a", "server_id": "gpu01"}],
                "action": "Read saved results",
                "resume": resume,
                "notify": "terminal",
            }
        )
    )
    group = client("register", str(request))
    event_id = group["events"][0]["id"]
    transport = Mock(
        watch=AsyncMock(
            return_value={
                "server_id": "gpu01",
                "worker": {},
                "jobs": {"a": job("a", JobStatus.SUCCEEDED).model_dump(mode="json")},
            }
        )
    )
    monkeypatch.setattr("gpuops.background.SshWorkerTransport", lambda **_: transport)
    delivery = Mock(send=Mock(return_value=subprocess.CompletedProcess([], 0, "accepted", "")))
    monkeypatch.setattr("gpuops.background.DeliveryRouter", lambda *_: delivery)
    email = Mock(side_effect=[OSError("offline"), None])
    monkeypatch.setattr("gpuops.followup_delivery.send_mail", email)
    client("check")
    event = client("show", event_id)
    assert event["status"] == ("queued" if resume else "observed")
    assert event["email_error"] == "offline"
    assert delivery.send.call_count == int(resume)
    if resume:
        client("check")
        assert email.call_count == 1  # still inside the retry delay
        retry_at = utc_now() + timedelta(minutes=2)
        monkeypatch.setattr("gpuops.followups.utc_now", lambda: retry_at)
        client("check")
        assert email.call_count == 2
        assert client("show", event_id)["email_sent_at"] is not None
        assert delivery.send.call_count == 1
    else:
        # Stopping a human-only event suppresses its pending email retry.
        client("stop", event_id)
        client("check")
        assert email.call_count == 1
        assert client("show", event_id)["status"] == "stopped"
    assert transport.watch.await_count == 1
    store = FollowupStore(tmp_path / ".local/state/gpuops/followups/records")
    assert len(store.list()) == 1


@pytest.mark.parametrize("harness", ["claude-desktop", "antigravity"])
def test_builtin_desktop_uses_shared_checker_and_original_session_receipts(
    client, tmp_path, monkeypatch, harness
):
    monkeypatch.delenv("CODEX_THREAD_ID")
    if harness == "claude-desktop":
        monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "claude-desktop")
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "original-desktop-session")
        adapter = "gpuops.claude_delivery.ClaudeDesktopSocket"
    else:
        monkeypatch.setenv("ANTIGRAVITY_CONVERSATION_ID", "original-desktop-session")
        adapter = "gpuops.antigravity_delivery.AntigravityAgentAPI"
        monkeypatch.setattr(f"{adapter}.resolve_workspace", Mock(return_value=tmp_path))
    request = tmp_path / "native.json"
    request.write_text(
        json.dumps(
            {
                "jobs": [{"run_id": "native", "server_id": "gpu01"}],
                "action": "Read the saved metrics and report here.",
            }
        )
    )
    group = client("register", str(request))
    event_id = group["events"][0]["id"]
    watch = AsyncMock(
        return_value={
            "server_id": "gpu01",
            "worker": {},
            "jobs": {"native": job("native", JobStatus.SUCCEEDED).model_dump(mode="json")},
        }
    )
    monkeypatch.setattr("gpuops.background.SshWorkerTransport", lambda **_: Mock(watch=watch))
    send = Mock(
        side_effect=[OSError("desktop unavailable"), subprocess.CompletedProcess([], 0, "sent", "")]
    )
    monkeypatch.setattr(f"{adapter}.send", send)
    client("check")
    assert client("show", event_id)["status"] == "ready"
    client("disable")
    client("check")
    assert send.call_count == 1
    monkeypatch.setattr(sys, "platform", "darwin")
    client("enable")
    client("check")
    queued = client("show", event_id)
    assert queued["status"] == "queued" and queued["harness"] == harness
    assert "job" not in queued and "message" not in queued
    queued = client("show", event_id, "--full")
    assert "--session" not in queued["message"] and "first_receipt" in queued["message"]
    assert client("acknowledge", event_id)["first_receipt"] is True
    assert client("acknowledge", event_id)["first_receipt"] is False
    assert (
        client("complete", event_id, "--summary", "Saved metrics compared.")["status"]
        == "completed"
    )
    client("check")
    assert watch.await_count == 1 and send.call_count == 2
