import asyncio
import json
import subprocess
from unittest.mock import AsyncMock, Mock

import pytest

from gpuops import background, followup_commands
from gpuops.cli import main
from gpuops.control import RemoteTarget, SubmissionJournal
from gpuops.followup_groups import RemoteJob, create_group
from gpuops.followups import (
    CodexQueue,
    Followup,
    FollowupStore,
)
from gpuops.models import JobRecord, JobSpec, JobStatus, utc_now


@pytest.fixture(autouse=True)
def local_only(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(background, "_launchctl", Mock(return_value=False))


@pytest.fixture
def checker(monkeypatch):
    bg = background.Background()
    store = bg.event_store()
    with store.lock():
        bg.set_switch_locked("followups", True)

    def setup(delivery, responses):
        def watch(target, ids):
            assert ids == ["experiment-1"]
            result = next(responses)
            if isinstance(result, Exception):
                raise result
            return {
                "server_id": target.server_id,
                "worker": {},
                "jobs": {ids[0]: result.model_dump(mode="json")},
            }

        transport = Mock(watch=AsyncMock(side_effect=watch))
        monkeypatch.setattr(background, "SshWorkerTransport", lambda **_: transport)
        monkeypatch.setattr(background, "DeliveryRouter", lambda *_: delivery)
        return transport, lambda: asyncio.run(bg.run_round(followup_only=True))

    return store, setup


@pytest.fixture
def followup(tmp_path):
    return Followup(
        run_id="experiment-1",
        server_id="gpu01",
        ssh_host="lab",
        thread_id="original-chat",
        workspace=str(tmp_path),
        action="Read metrics.json, compare the baseline and report in this chat.",
    )


def register(followup):
    bg = background.Background()
    group = create_group(
        bg.group_store(),
        bg.event_store(),
        [
            RemoteJob(
                run_id=followup.run_id, server_id=followup.server_id, ssh_host=followup.ssh_host
            )
        ],
        thread_id=followup.thread_id,
        workspace=followup.workspace,
        action=followup.action,
    )
    return group.event_id


def job(status):
    return JobRecord(
        run_id="experiment-1",
        spec=JobSpec(
            id="experiment",
            project="research",
            command=["python", "train.py"],
            working_directory="/data/research",
        ),
        status=status,
        finished_at=utc_now() if status.terminal else None,
    )


def test_completion_survives_offline_restart_and_is_delivered_once(checker, followup):
    store, setup = checker
    event_id = register(followup)
    delivery = Mock(send=Mock(return_value=subprocess.CompletedProcess([], 0, "queue receipt", "")))
    transport, check = setup(
        delivery, iter([OSError("offline"), job(JobStatus.QUEUED), job(JobStatus.FAILED)])
    )
    for _ in range(4):
        check()
    saved = store.get(event_id)
    assert transport.watch.call_count == 3
    assert delivery.send.call_count == 1
    assert saved.status == "queued" and saved.received_at is None
    assert saved.job.status == JobStatus.FAILED and saved.error is None
    assert saved.outcomes == [
        {
            "server_id": "gpu01",
            "run_id": "experiment-1",
            "status": "failed",
            "exit_code": None,
            "console_incomplete": False,
            "failure_reason": None,
            "remote_workspace": "/data/research",
        }
    ]
    assert saved.action == followup.action and saved.workspace == followup.workspace
    assert "1 failed" in saved.message and "first_receipt=true" in saved.message
    assert f"gpuops followup acknowledge {event_id} --json" in saved.message
    assert followup.action not in saved.message and saved.workspace not in saved.message
    assert saved.receipt == "queue receipt"


def test_unavailable_cli_retries_persisted_message_without_requerying_job(checker, followup):
    store, setup = checker
    event_id = register(followup)
    delivery = Mock(
        send=Mock(
            side_effect=[
                FileNotFoundError("Codex offline"),
                subprocess.CompletedProcess([], 0, "accepted", ""),
            ]
        )
    )
    transport, check = setup(delivery, iter([job(JobStatus.SUCCEEDED)]))
    check()
    first = store.get(event_id)
    assert first.status == "ready" and first.message is not None
    check()
    assert store.get(event_id).message == first.message
    assert transport.watch.call_count == 1 and delivery.send.call_count == 2


@pytest.mark.parametrize("interrupted", [False, True])
def test_uncertain_delivery_does_not_blindly_repeat(checker, followup, interrupted):
    store, setup = checker
    if interrupted:
        followup.status = "sending"
        store.save(followup)
        event_id = followup.id
    else:
        event_id = register(followup)
    delivery = Mock(send=Mock(side_effect=subprocess.TimeoutExpired("codex", 30)))
    _, check = setup(delivery, iter([job(JobStatus.SUCCEEDED)]))
    for _ in range(2):
        check()
    assert store.get(event_id).status == "delivery_unknown"
    assert delivery.send.call_count == (0 if interrupted else 1)


def test_registration_and_original_chat_receipt_are_distinct_from_analysis(
    tmp_path, followup, monkeypatch
):
    store = FollowupStore(tmp_path / "records")
    followup.status = "queued"
    store.save(followup)
    monkeypatch.setenv("CODEX_THREAD_ID", "other-chat")
    with pytest.raises(ValueError):
        store.acknowledge(followup.id)
    monkeypatch.setenv("CODEX_THREAD_ID", followup.thread_id)
    received, first_receipt = store.acknowledge(followup.id)
    assert first_receipt
    assert received.status == "received" and received.completed_at is None
    assert store.acknowledge(followup.id) == (received, False)
    completed, first_receipt = store.acknowledge(followup.id, summary="Loss decreased.")
    assert not first_receipt
    assert completed.status == "completed" and completed.summary == "Loss decreased."
    assert store.acknowledge(followup.id) == (completed, False)


def test_queue_targets_exact_chat_and_home_without_starting_a_model(followup, monkeypatch):
    followup.message = "completion message"
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, "accepted", ""))
    monkeypatch.setattr(subprocess, "run", runner)
    CodexQueue("/tools/codex", "/codex-home").send(followup)
    args, kwargs = runner.call_args
    assert args[0] == [
        "/tools/codex",
        "queue",
        "--thread",
        "original-chat",
        "--message",
        "completion message",
    ]
    assert kwargs["cwd"] == followup.workspace
    assert kwargs["env"]["CODEX_HOME"] == "/codex-home"


def test_cli_stops_only_unsubmitted_followup_not_experiment(tmp_path, capsys, followup):
    store = FollowupStore(tmp_path / ".local/state/gpuops/followups/records")
    store.save(followup)
    assert main(["followup", "stop", followup.id, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "stopped"
    followup.status = "queued"
    store.save(followup)
    assert main(["followup", "stop", followup.id, "--json"]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]
    assert store.get(followup.id).status == "queued"


def test_cli_registration_uses_original_chat_and_journal(tmp_path, monkeypatch, capsys):
    thread_id = "00000000-0000-4000-8000-000000000001"
    monkeypatch.setenv("CODEX_THREAD_ID", thread_id)
    monkeypatch.chdir(tmp_path)
    setup = Mock()
    monkeypatch.setattr(followup_commands, "prepare_delivery", setup)
    spec = job(JobStatus.QUEUED).spec
    journal = SubmissionJournal(tmp_path / ".local/state/gpuops/control-journal")
    journal.create_pending(
        run_id="experiment-1",
        target=RemoteTarget("gpu01", "lab"),
        request_spec=spec,
        frozen_spec=spec,
        now=utc_now(),
    )
    path = tmp_path / "followup.json"
    request = {
        "jobs": [{"run_id": "experiment-1", "server_id": "gpu02"}],
        "action": "Read the saved metrics",
    }
    path.write_text(json.dumps(request))
    args = ["followup", "register", str(path), "--json", "--full"]
    assert main(args) == 1
    assert "conflicts" in json.loads(capsys.readouterr().out)["error"]
    setup.assert_not_called()
    del request["jobs"][0]["server_id"]
    path.write_text(json.dumps(request))
    assert main(args) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["thread_id"] == thread_id and row["workspace"] == str(tmp_path.resolve())
    assert row["members"][0]["ssh_host"] == "lab" and row["status"] == "waiting"
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["id"] == row["id"]


def test_unknown_delivery_can_be_explicitly_retried_from_original_chat(
    tmp_path, monkeypatch, capsys, followup
):
    store = FollowupStore(tmp_path / ".local/state/gpuops/followups/records")
    followup.status = "delivery_unknown"
    store.save(followup)
    monkeypatch.setenv("CODEX_THREAD_ID", "other-chat")
    assert main(["followup", "retry", followup.id, "--json"]) == 1
    capsys.readouterr()
    assert store.get(followup.id).status == "delivery_unknown"
    monkeypatch.setenv("CODEX_THREAD_ID", followup.thread_id)
    assert main(["followup", "retry", followup.id, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"


TOP_LEVEL_HELP = (
    "Codex CLI\n\nUsage: codex [OPTIONS] [PROMPT]\n\n"
    "  queue  Queue a message for an existing session\n"
)
QUEUE_HELP = "Usage: codex queue [OPTIONS] --thread <THREAD> --message <TEXT>\n"


@pytest.mark.parametrize("supported", [False, True])
def test_prepare_delivery_requires_the_queue_subcommand_help(tmp_path, monkeypatch, supported):
    # Unknown subcommands print Codex's top-level help and still exit 0.
    help_text = QUEUE_HELP if supported else TOP_LEVEL_HELP
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[1:] == ["queue", "--help"]:
            return subprocess.CompletedProcess(command, 0, help_text, "")
        return subprocess.CompletedProcess(command, int(command[1] == "print"), "", "")

    monkeypatch.setattr(followup_commands.sys, "platform", "darwin")
    monkeypatch.setattr(followup_commands.shutil, "which", lambda _name: "/tools/codex")
    monkeypatch.setattr(followup_commands.subprocess, "run", run)
    settings = tmp_path / "codex.json"

    if not supported:
        with pytest.raises(ValueError, match="does not support queue"):
            followup_commands.prepare_delivery(tmp_path)
        assert not settings.exists()
    else:
        followup_commands.prepare_delivery(tmp_path)
        assert json.loads(settings.read_text())["executable"] == "/tools/codex"
    assert calls == [["/tools/codex", "queue", "--help"]]


def test_delivery_does_not_reopen_inactive_events(tmp_path, monkeypatch, followup):
    from gpuops.followups import deliver_followups

    store = FollowupStore(tmp_path / "records")
    for status in ("queued", "received", "completed", "stopped", "observed"):
        store.save(Followup(**{**followup.model_dump(exclude={"id"}), "status": status}))
    get = Mock(wraps=store.get)
    monkeypatch.setattr(store, "get", get)
    deliver_followups(store, Mock(), lambda: True, set())
    get.assert_not_called()


def test_unreadable_record_does_not_block_other_followups(checker, capsys, followup):
    store, setup = checker
    event_id = register(followup)
    unreadable = store.directory / "00000000-0000-4000-8000-0000000000ff.json"
    unreadable.write_text('{"unexpected": true}')
    delivery = Mock(send=Mock(return_value=subprocess.CompletedProcess([], 0, "accepted", "")))

    _, check = setup(delivery, iter([job(JobStatus.SUCCEEDED)]))
    check()

    assert store.get(event_id).status == "queued"
    assert main(["followup", "list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["followups"] == [] and listing["event_counts"] == {"queued": 1}
    assert listing["invalid_records"] == [unreadable.name]
    assert main(["followup", "list", "--json", "--full"]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert [row["id"] for row in listing["followups"]] == [event_id]
    assert [row["path"] for row in listing["invalid_records"]] == [str(unreadable)]


def test_failed_email_backs_off_exponentially_up_to_one_hour(tmp_path, monkeypatch, followup):
    from gpuops import followups as module

    store = FollowupStore(tmp_path / "records")
    now = utc_now()
    monkeypatch.setattr(module, "utc_now", lambda: now)
    logins = []

    def sender(_followup):
        logins.append(now)
        raise OSError("535 authentication failed")

    followup.status = "observed"
    followup.job = job(JobStatus.SUCCEEDED)
    followup.notify = "terminal"
    store.save(followup)
    delays = []
    for _ in range(9):
        module._deliver_email(store, followup.id, sender, lambda: True)
        module._deliver_email(
            store, followup.id, sender, lambda: True
        )  # inside the delay: no new login
        followup = store.get(followup.id)
        delays.append((followup.email_next_attempt_at - now).total_seconds() / 60)
        now = followup.email_next_attempt_at

    assert len(logins) == 9
    assert delays == [1, 2, 4, 8, 16, 32, 60, 60, 60]
    saved = store.get(followup.id)
    assert saved.email_attempts == 9 and saved.email_error == "535 authentication failed"
