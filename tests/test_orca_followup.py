"""Follow-ups registered from an Orca chat, through the public CLI with a fake delivery."""

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gpuops.cli import main
from gpuops.followup_registration import (
    FollowupTarget,
    detect_origin,
    resolve_target,
    validate_receipt_session,
)
from gpuops.models import JobRecord, JobSpec, JobStatus, utc_now

ORCA = "00000000-0000-4000-8000-00000000000a"
OTHER = "00000000-0000-4000-8000-00000000000b"
INNER = "00000000-0000-4000-8000-00000000000c"
MARKER = {"ORCA_STRUCTURED_SESSION": "1"}
IN_ORCA = {**MARKER, "ORCA_AGENT_SESSION_ID": ORCA}
CODEX = {"CODEX_THREAD_ID": INNER}
CLAUDE = {"CLAUDE_CODE_SESSION_ID": INNER, "CLAUDE_CODE_ENTRYPOINT": "claude-desktop"}


@pytest.fixture
def enter(monkeypatch):
    """Switch to a chat with exactly these variables."""

    def switch(variables):
        for name in {*IN_ORCA, *CODEX, *CLAUDE}:
            monkeypatch.delenv(name, raising=False)
        for name, value in variables.items():
            monkeypatch.setenv(name, value)

    return switch


@pytest.fixture
def client(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "platform", "darwin")
    # The real launchd label and the real chats belong to the developer.
    monkeypatch.setattr("gpuops.background._launchctl", Mock(return_value=True))
    send = Mock(return_value=subprocess.CompletedProcess([], 0, "accepted", ""))
    monkeypatch.setattr("gpuops.background.DeliveryRouter", lambda *_: Mock(send=send))
    finished = JobRecord(
        run_id="a",
        spec=JobSpec(id="a", project="tests", command=["true"], working_directory="/research"),
        status=JobStatus.SUCCEEDED,
        finished_at=utc_now(),
    ).model_dump(mode="json")
    transport = Mock(
        spec=["watch"], watch=AsyncMock(return_value={"worker": {}, "jobs": {"a": finished}})
    )
    monkeypatch.setattr("gpuops.background.SshWorkerTransport", lambda **_: transport)
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", lambda **_: transport)

    def run(*args, code=0):
        assert main([*args, "--json"]) == code
        return json.loads(capsys.readouterr().out)

    def register(code=0, **target):
        request = tmp_path / "request.json"
        jobs = [{"run_id": "a", "server_id": "gpu01"}]
        request.write_text(json.dumps({"jobs": jobs, "action": "Compare.", "target": target}))
        return run("followup", "register", str(request), code=code)

    def configure():
        settings = tmp_path / "adapter.json"
        settings.write_text(json.dumps({"command": ["never-executed"]}))
        run("followup", "adapter", "orca-chat", str(settings))

    return SimpleNamespace(
        followup=lambda *args, **kwargs: run("followup", *args, **kwargs),
        waiting=lambda: run("wait", "a", "--server", "gpu01").get("existing_followup_ids", []),
        register=register,
        configure=configure,
        send=send,
    )


@pytest.mark.parametrize(
    ("chat", "origin"),
    [
        (IN_ORCA, ("orca-chat", ORCA)),
        ({**IN_ORCA, **CODEX, **CLAUDE}, ("orca-chat", ORCA)),
        # A broken Orca identity must not bind the inner Agent instead.
        ({**MARKER, **CODEX}, "ORCA_AGENT_SESSION_ID"),
        ({**MARKER, "ORCA_AGENT_SESSION_ID": "", **CODEX}, "ORCA_AGENT_SESSION_ID"),
        ({**MARKER, "ORCA_AGENT_SESSION_ID": "not-a-uuid", **CODEX}, "must be a UUID"),
        # Without the marker, detection is unchanged.
        ({**CODEX, "ORCA_STRUCTURED_SESSION": ""}, ("codex-desktop", INNER)),
        ({**CODEX, **CLAUDE}, "ambiguous"),
        ({}, None),
    ],
)
def test_outer_orca_chat_is_the_origin(enter, chat, origin):
    enter(chat)
    if isinstance(origin, str):
        with pytest.raises(ValueError, match=origin):
            detect_origin()
    else:
        assert detect_origin() == origin


def test_explicit_target_decides_but_cannot_name_another_orca_chat(enter):
    enter({**IN_ORCA, **CODEX})
    for target, expected in [
        ({"harness": "orca-chat"}, ("orca-chat", ORCA)),
        ({"session_id": ORCA}, ("orca-chat", ORCA)),
        ({"session_id": f"orca_session_id:{ORCA.upper()}"}, ("orca-chat", ORCA)),
        ({"harness": "codex-desktop"}, ("codex-desktop", INNER)),
        ({"harness": "custom", "session_id": "mine"}, ("custom", "mine")),
    ]:
        assert resolve_target(FollowupTarget(**target))[:2] == expected
    for target in [{"session_id": OTHER}, {"harness": "orca-chat", "session_id": OTHER}]:
        with pytest.raises(ValueError, match="conflicts with the current orca-chat"):
            resolve_target(FollowupTarget(**target))


def test_explicit_receipt_id_works_when_orca_does_not_expose_the_session(enter):
    # Tools of a provider process shared by several chats get the marker without an ID.
    for chat in ({}, MARKER):
        enter(chat)
        target = FollowupTarget(harness="orca-chat", session_id=ORCA)
        assert resolve_target(target)[:2] == ("orca-chat", ORCA)
        validate_receipt_session("orca-chat", ORCA, ORCA)
        for claim in (None, OTHER):
            with pytest.raises(ValueError):
                validate_receipt_session("orca-chat", ORCA, claim)


def test_orca_chat_owns_its_followup_from_registration_to_completion(client, enter):
    here, elsewhere = {**IN_ORCA, **CODEX}, {**IN_ORCA, **CODEX, "ORCA_AGENT_SESSION_ID": OTHER}
    enter(here)
    capabilities = client.followup("capabilities")
    assert capabilities["detected_harness"] == "orca-chat"
    assert "orca-chat" in capabilities["origin_error"]
    assert ORCA not in json.dumps(capabilities) and INNER not in json.dumps(capabilities)
    assert "orca-chat" in json.dumps(client.register(code=1))  # no adapter yet
    assert client.followup("list")["groups"] == []
    client.configure()
    assert "origin_error" not in client.followup("capabilities")
    group = client.register()
    assert client.waiting() == [group["id"]]
    enter(elsewhere)
    assert client.waiting() == []

    enter({})  # the background checker has no chat of its own
    client.followup("check")
    [event] = [call.args[0] for call in client.send.call_args_list]
    assert (event.harness, event.thread_id) == ("orca-chat", ORCA)
    assert f"acknowledge {event.id} --json" in event.message and "--session" not in event.message

    enter(elsewhere)
    for claim in ([], ["--session", ORCA]):
        client.followup("acknowledge", event.id, *claim, code=1)
        client.followup("complete", event.id, "--summary", "stolen", *claim, code=1)
    enter(here)
    assert client.followup("acknowledge", event.id)["first_receipt"] is True
    assert client.followup("acknowledge", event.id)["first_receipt"] is False
    assert client.followup("complete", event.id, "--summary", "Done.")["status"] == "completed"
    assert client.waiting() == []
    client.followup("check")
    assert client.send.call_count == 1


def test_short_registration_preserves_an_existing_action_and_reuses_its_event(client, enter):
    enter(IN_ORCA)
    client.configure()
    one = ("register", "--run-id", "a", "--server", "gpu01")
    group = client.followup(*one, "--action", "Inspect scores.")
    assert group["armed"] and group["job_count"] == 1
    again = client.followup(*one, "--run-id", "a")
    assert again["id"] == group["id"] and "existing_followup_ids" not in again
    assert client.followup("show", group["id"])["action"] == "Inspect scores."
    assert not client.followup(*one, "--action", "Change it", code=1)["ok"]
    client.followup("check")
    assert client.send.call_count == 1
    assert not client.followup(*one)["armed"]
    assert client.send.call_count == 1


def test_short_registration_defaults_to_one_group_and_validates_options(client, enter):
    enter(IN_ORCA)
    client.configure()
    for invalid in (
        [],
        ["--run-id", "a", "--batch", "b"],
        ["--batch", "b", "--server", "s"],
        ["file.json", "--action", "ignored"],
    ):
        assert client.followup("register", *invalid, code=2)["error_code"] == "invalid_argument"
    args = ("register", "--server", "gpu01", "--run-id", "a", "--run-id", "b")
    group = client.followup(*args)
    assert group["armed"] and group["job_count"] == 2 and group["mode"] == "all_terminal"
    assert client.followup("show", group["id"])["action"]
    assert client.followup(*args, "--run-id", "c")["existing_followup_ids"] == [group["id"]]


@pytest.mark.parametrize("saved_id", [ORCA, f"orca_session_id:{ORCA}"])
def test_orca_group_saved_by_an_earlier_client_needs_no_new_registration(
    client, enter, monkeypatch, saved_id
):
    client.configure()
    enter(CODEX)
    with monkeypatch.context() as earlier:
        # Earlier clients stored the explicit ID exactly as given.
        earlier.setattr("gpuops.followup_registration._registration_session", lambda _, i: i)
        group = client.register(harness="orca-chat", session_id=saved_id)
    assert client.followup("show", group["id"])["thread_id"] == saved_id

    enter({**IN_ORCA, **CODEX})
    assert client.waiting() == [group["id"]]
    assert client.register()["id"] == group["id"]
    client.followup("check")
    event = client.send.call_args.args[0].id
    # Messages already delivered by the earlier client carry --session.
    receipt = client.followup("acknowledge", event, "--session", saved_id)
    assert receipt["first_receipt"] is True
    assert client.followup("complete", event, "--summary", "Done.")["status"] == "completed"
    assert client.send.call_count == 1


def test_codex_group_registered_earlier_in_the_same_orca_chat_still_works(
    client, enter, monkeypatch
):
    monkeypatch.setattr("gpuops.followup_commands.prepare_delivery", Mock())
    enter(CODEX)
    group = client.register()
    enter({**IN_ORCA, **CODEX})
    assert client.waiting() == [group["id"]]
    client.followup("check")
    event = client.send.call_args.args[0]
    assert (event.harness, event.thread_id) == ("codex-desktop", INNER)
    assert client.followup("acknowledge", event.id)["first_receipt"] is True


def test_short_registration_reports_unloaded_checker_and_allows_retry(client, enter, monkeypatch):
    enter(IN_ORCA)
    client.configure()
    args = ("register", "--run-id", "a", "--server", "gpu01")
    with monkeypatch.context() as offline:
        offline.setattr("gpuops.background._launchctl", Mock(return_value=False))
        saved = client.followup(*args)
    assert not saved["armed"] and saved["background_error"]
    active = client.followup(*args)
    assert active["armed"] and active["id"] == saved["id"]
