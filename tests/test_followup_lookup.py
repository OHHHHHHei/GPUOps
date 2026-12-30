import json
from unittest.mock import Mock

import pytest

from gpuops import background
from gpuops.cli import main
from gpuops.control import RemoteTarget
from gpuops.followup_groups import RemoteJob, apply_group_observations, create_group, stop_group
from gpuops.followup_lookup import lookup_by_run
from gpuops.followups import Followup
from gpuops.models import JobRecord, JobSpec, JobStatus, utc_now

PRIVATE = ("private-action", "private-context", "private-host", "private-command", "private-error")


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(background, "_launchctl", Mock(side_effect=AssertionError("launchd")))
    monkeypatch.setattr(background, "SshWorkerTransport", Mock(side_effect=AssertionError("ssh")))
    state = background.Background()
    return state.group_store(), state.event_store()


def job(run_id, status):
    return JobRecord(
        run_id=run_id,
        spec=JobSpec(
            id=run_id, project="tests", command=["private-command"], working_directory="/work"
        ),
        status=status,
        finished_at=utc_now() if status.terminal else None,
    )


def register(saved, *run_ids, **options):
    return create_group(
        *saved,
        [RemoteJob(run_id=run_id, server_id="gpu", ssh_host="private-host") for run_id in run_ids],
        workspace="/local/project",
        action="private-action",
        context={"note": "private-context"},
        **{"thread_id": "chat-1", **options},
    )


def finish(saved, *run_ids):
    groups, events = saved
    seen = {
        (RemoteTarget("gpu", "private-host"), run_id): job(run_id, JobStatus.SUCCEEDED)
        for run_id in run_ids
    }
    apply_group_observations(groups, events, seen)


def set_event(events, event_id, status):
    event = events.get(event_id)
    event.status = status
    event.error = "private-error"
    events.save(event)


def lookup(saved, *run_ids):
    groups, events = saved
    result = lookup_by_run(events, groups, run_ids)
    assert not any(value in json.dumps(result) for value in PRIVATE)
    return result


def test_all_terminal_group_is_found_by_any_member(saved):
    group = register(saved, "a", "b", "c", name="round")
    register(saved, "unrelated")
    finish(saved, "b")

    result = lookup(saved, "a", "b", "missing")
    (row,) = result["groups"]
    assert (row["id"], row["name"], row["thread_id"]) == (group.id, "round", "chat-1")
    assert (row["status"], row["active"]) == ("waiting", True)
    assert (row["job_count"], row["unfinished_jobs"]) == (3, 2)
    assert [(item["run_id"], item["status"]) for item in row["jobs"]] == [
        ("a", None),
        ("b", "succeeded"),
    ]
    assert row["events"] == [{"id": group.event_id, "status": "pending", "queued_at": None}]
    assert result["unmatched_run_ids"] == ["missing"]
    assert result["followups"] == result["invalid_records"] == []

    # "c" triggers the shared event, but it still belongs to the other members.
    finish(saved, "a", "c")
    for status, active in [
        ("ready", True),
        ("queued", True),
        ("delivery_unknown", True),
        ("received", False),
        ("completed", False),
        ("stopped", False),
    ]:
        set_event(saved[1], group.event_id, status)
        result = lookup(saved, "a")
        assert result["groups"][0]["events"][0]["status"] == status
        assert result["groups"][0]["active"] is active
        assert result["followups"] == []


def test_per_job_group_reports_only_events_for_requested_jobs(saved):
    group = register(saved, "a", "b", mode="per_job")
    finish(saved, "a")
    first, second = (member.event_id for member in group.members)
    set_event(saved[1], first, "completed")

    done, waiting = (lookup(saved, run_id)["groups"][0] for run_id in ("a", "b"))
    assert [event["id"] for event in done["events"]] == [first]
    assert (done["active"], done["job_count"], done["unfinished_jobs"]) == (False, 2, 1)
    assert [event["id"] for event in waiting["events"]] == [second]
    assert waiting["active"] is True
    assert waiting["jobs"][0]["event_id"] == second


def test_stopped_group_is_inactive_unless_a_message_was_already_queued(saved):
    waiting = register(saved, "a")
    stop_group(*saved, waiting.id)
    row = lookup(saved, "a")["groups"][0]
    assert (row["status"], row["active"]) == ("stopped", False)

    sent = register(saved, "b")
    finish(saved, "b")
    set_event(saved[1], sent.event_id, "queued")
    stop_group(*saved, sent.id)
    row = lookup(saved, "b")["groups"][0]
    assert (row["status"], row["active"]) == ("stopped", True)


def test_events_without_a_readable_group_are_still_found(saved):
    groups, events = saved
    single = Followup(
        run_id="old",
        server_id="gpu",
        ssh_host="private-host",
        thread_id="chat-2",
        workspace="/local/project",
        action="private-action",
        status="queued",
        job=job("old", JobStatus.FAILED),
        message="private-command",
    )
    events.save(single)
    combined = register(saved, "a", "b")
    separate = register(saved, "c", "d", mode="per_job")
    finish(saved, "a", "b", "c")
    for group in (combined, separate):
        (groups.directory / f"{group.id}.json").write_text('{"run_id": "a", "x": "private-error"')

    result = lookup(saved, "old", "a", "c", "d")
    assert result["groups"] == []
    rows = {row["id"]: row for row in result["followups"]}
    assert set(rows) == {single.id, combined.event_id, separate.members[0].event_id}
    old = rows[single.id]
    assert (old["group_id"], old["thread_id"], old["active"]) == (None, "chat-2", True)
    assert old["jobs"] == [{"run_id": "old", "server_id": "gpu", "status": "failed"}]
    assert rows[combined.event_id]["group_id"] == combined.id
    assert rows[combined.event_id]["job_count"] == 2
    # The event for "c" snapshots its sibling "d" without covering it.
    assert result["unmatched_run_ids"] == ["d"]
    assert {(row["kind"], row["id"]) for row in result["invalid_records"]} == {
        ("group", combined.id),
        ("group", separate.id),
    }
    assert all(row["mentioned_run_ids"] == ["a"] for row in result["invalid_records"])


def test_unreadable_event_does_not_hide_its_group(saved):
    group = register(saved, "a")
    finish(saved, "a")
    # 0.5 single-job registrations used this status, which 0.6 cannot read.
    path = saved[1].directory / f"{group.event_id}.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "status": "waiting"}))
    result = lookup(saved, "a")
    assert result["groups"][0]["events"][0]["status"] == "invalid"
    assert result["groups"][0]["active"] is False
    assert result["invalid_records"] == [
        {"kind": "event", "id": group.event_id, "mentioned_run_ids": ["a"]}
    ]


def test_cli_accepts_a_batch_and_keeps_the_default_list(saved, capsys):
    first, second = register(saved, "a"), register(saved, "b")

    def call(*args):
        code = main(["followup", "list", *args, "--json"])
        output = capsys.readouterr().out
        return code, json.loads(output), output

    code, result, output = call("--run-id", "b", "--run-id", "a", "--run-id", "b")
    assert (code, result["ok"], result["run_ids"]) == (0, True, ["a", "b"])
    assert {row["id"] for row in result["groups"]} == {first.id, second.id}
    assert not any(value in output for value in PRIVATE)

    code, result, _ = call("--run-id", "none")
    assert (code, result["groups"], result["unmatched_run_ids"]) == (0, [], ["none"])
    code, result, _ = call("--run-id", "../a")
    assert (code, result["error_code"]) == (1, "invalid_argument")

    code, result, output = call()
    assert result["total"] == 2 and result["next_offset"] is None
    assert not any(value in output for value in PRIVATE)
    code, result, output = call("--full")
    assert set(result) == {"ok", "followups", "groups", "invalid_records"}
    assert len(result["groups"]) == 2
    assert "private-action" in output


def test_list_pages_groups_once_even_with_many_per_job_events(saved, capsys):
    runs = [f"run-{i}" for i in range(20)]
    group = register(saved, *runs, mode="per_job")
    finish(saved, *runs)
    expected = {register(saved, f"other-{i}").id for i in range(11)} | {group.id}

    assert main(["followup", "list", "--json"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["total"] == 12 and first["next_offset"] == 10
    assert first["event_counts"] == {"ready": 20}
    assert main(["followup", "list", "--json", "--offset", "10"]) == 0
    raw = capsys.readouterr().out
    second = json.loads(raw)
    assert not any(s in raw for s in PRIVATE)
    assert not first["followups"] and not second["followups"]
    assert len(second["groups"]) == 2 and second["next_offset"] is None
    assert {g["id"] for g in first["groups"] + second["groups"]} == expected
    assert len(raw.encode()) < 1200
