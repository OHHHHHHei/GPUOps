"""Agent-owned waits use read-only batch RPCs and leave existing follow-ups alone."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from unittest.mock import AsyncMock, Mock, patch

import pytest

from gpuops import watch
from gpuops.background import Background
from gpuops.cli import main
from gpuops.control import RemoteTarget, SubmissionJournal
from gpuops.followup_groups import RemoteJob, create_group
from gpuops.models import JobRecord, JobSpec, JobStatus, utc_now
from gpuops.ssh import SSHTimeoutError
from gpuops.transport import RemoteWorkerError


@pytest.fixture
def client(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(watch, "WAIT_INTERVAL_SECONDS", 0)
    transport = Mock(spec=["watch"])
    transport.watch = AsyncMock()
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", lambda **kwargs: transport)
    monkeypatch.setattr("gpuops.background._launchctl", Mock(side_effect=AssertionError))

    def invoke(*args, code=0, command="wait"):
        assert main([command, *args, "--json"]) == code
        captured = capsys.readouterr()
        return json.loads(captured.out), captured.err

    return transport.watch, invoke


def test_watch_uses_first_read_as_baseline_even_with_a_finished_member(client):
    remote, invoke = client
    remote.side_effect = [
        response(a="failed", b="queued"),
        response(b="queued"),
        response(b="succeeded"),
    ]
    payload, err = invoke("b", "a", "b", "--server", "gpu01", "--until-change", command="watch")
    assert payload["ok"] and payload["all_terminal"] and not err
    assert [call.args[1] for call in remote.await_args_list] == [["a", "b"], ["b"], ["b"]]
    b, a = payload["jobs"]
    assert b["previous_status"] == "queued" and b["exit_code"] == 0
    assert "previous_status" not in a and a["exit_code"] == 7 and a["console_incomplete"]
    assert "pending_run_ids" not in payload

    remote.side_effect = [response(a="failed", b="succeeded")]
    current, _ = invoke("a", "b", "--server", "gpu01", "--until-change", command="watch")
    assert current["all_terminal"] and all("previous_status" not in j for j in current["jobs"])


def test_watch_preserves_warnings_and_marks_unavailable_rows(client):
    remote, invoke = client
    response_data = response(a="succeeded", b="cancelled", c="queued")
    response_data["jobs"]["d"] = None
    response_data["observations"] = {
        "a": {"result": {"status": "changed_after_finish", "path": "/artifact"}},
        "c": {"health": {"status": "possibly_stalled"}},
    }
    remote.side_effect = [response_data, ConnectionError("offline")]
    partial, _ = invoke("a", "b", "c", "d", "--server", "gpu01", command="watch", code=1)
    a, b, c, d = partial["jobs"]
    assert partial["error_code"] == "job_not_found"
    assert a["observation"]["result"]["status"] == "changed_after_finish"
    assert b["status"] == "cancelled" and b["exit_code"] is None
    assert c["observation"]["health"]["status"] == "possibly_stalled"
    assert d["status"] is None and d["observation_error"]
    offline, _ = invoke("a", "--server", "gpu01", command="watch", code=1)
    assert offline["error_code"] == "transport_error" and remote.await_count == 2


@pytest.mark.parametrize(
    ("command", "code", "error"),
    [
        ("watch", 124, "wait_timeout"),
        ("watch", 1, "transport_error"),
        ("wait", 124, "wait_timeout"),
    ],
)
def test_partial_round_marks_stale_host_and_keeps_other_result(
    client, short_timeout, command, code, error
):
    remote, invoke = client
    keys = [watch.job_key("gpu01", "lab1", "a"), watch.job_key("gpu02", "lab2", "b")]

    async def observe(target, ids):
        if remote.await_count <= 2:
            return response(**{ids[0]: "queued"})
        if ids == ["b"]:
            if error == "transport_error":
                raise ConnectionError("offline")
            await asyncio.Event().wait()
        return response(a="succeeded")

    remote.side_effect = observe
    flags = ["--until-change"] if command == "watch" else []
    with patch("gpuops.watch.resolve_jobs", return_value=keys):
        result, _ = invoke("a", "b", *flags, "--timeout", "1", command=command, code=code)
    a, b = result["jobs"]
    assert result["error_code"] == error and not result["all_terminal"]
    assert a["status"] == "succeeded" and b["status"] == "queued"
    if command == "watch":
        assert a["previous_status"] == "queued"
    else:
        assert result["pending_run_ids"] == ["b"]
    expected = "offline" if code == 1 else "query interrupted before a reply"
    assert b["observation_error"] == expected


@pytest.fixture
def short_timeout(monkeypatch):
    """The CLI accepts whole seconds. Expire sooner without changing the wait itself."""
    wait = watch.wait_for_jobs
    monkeypatch.setattr(
        watch,
        "wait_for_jobs",
        lambda *args, timeout, **kwargs: wait(*args, timeout=timeout / 5, **kwargs),
    )


def spec(server="gpu01"):
    return JobSpec(
        id="example",
        project="tests",
        command=["private-command"],
        working_directory="/work",
        resources={"host": server},
    )


def response(**statuses):
    jobs = {}
    for run_id, status in statuses.items():
        jobs[run_id] = JobRecord(
            run_id=run_id,
            spec=spec(),
            status=status,
            exit_code={"succeeded": 0, "failed": 7}.get(status),
            finished_at=utc_now() if JobStatus(status).terminal else None,
            console_incomplete=status == "failed",
        ).model_dump(mode="json")
    return {"worker": {}, "jobs": jobs}


def test_wait_shares_requests_and_only_rechecks_unfinished_jobs(client, tmp_path):
    remote, invoke = client
    journal = SubmissionJournal(tmp_path / ".local/state/gpuops/control-journal")
    for run_id, server in [("a", "gpu01"), ("b", "gpu02"), ("c", "gpu01")]:
        journal.create_pending(
            run_id=run_id,
            target=RemoteTarget(server, f"original-{server}"),
            request_spec=spec(server),
            frozen_spec=spec(server),
            now=utc_now(),
        )

    def observe(target, ids):
        assert target.ssh_host == f"original-{target.server_id}"
        if target.server_id == "gpu02":
            return response(b="succeeded")
        if ids == ["a", "c"]:
            return response(a="queued", c="succeeded")
        return response(a="succeeded")

    remote.side_effect = observe
    result, err = invoke("c", "b", "a", "c", "--timeout", "10")
    assert not err and result["all_terminal"] and result["ok"]
    assert result["pending_run_ids"] == []
    assert [row["run_id"] for row in result["jobs"]] == ["c", "b", "a"]
    assert all(row["exit_code"] == 0 for row in result["jobs"])
    assert "private-command" not in json.dumps(result)
    assert [call.args[1] for call in remote.await_args_list] == [["a", "c"], ["b"], ["a"]]
    assert not Background().followup_root.exists()
    remote.reset_mock()
    conflict, _ = invoke("b", "--server", "gpu01", code=1)
    assert "conflicts" in conflict["error"]
    remote.assert_not_called()


@pytest.mark.parametrize("status", ["failed", "cancelled"])
@pytest.mark.parametrize("early", [False, True])
def test_wait_reports_unsuccessful_jobs_without_cancelling_the_rest(client, status, early):
    remote, invoke = client
    remote.side_effect = [response(a=status, b="queued"), response(b="succeeded")]
    flags = ["--fail-fast"] if early else []
    result, _ = invoke("a", "b", "--server", "gpu01", *flags, code=1)
    assert result["error_code"] == "job_unsuccessful"
    assert result["all_terminal"] is not early
    assert result["pending_run_ids"] == (["b"] if early else [])
    assert result["jobs"][0]["status"] == status
    assert result["jobs"][0].get("console_incomplete", False) == (status == "failed")
    assert remote.await_count == (1 if early else 2)


def test_wait_retries_connection_failures_but_stops_on_missing_job(client):
    remote, invoke = client
    remote.side_effect = [
        SSHTimeoutError("offline"),
        RemoteWorkerError("transport_error", "connection lost"),
        ConnectionError("unreachable"),
        response(a="succeeded"),
    ]
    result, _ = invoke("a", "--server", "gpu01", "--timeout", "10")
    assert result["ok"] and "observation_error" not in result["jobs"][0]
    remote.side_effect = [{"worker": {}, "jobs": {"a": None}}]
    result, _ = invoke("a", "--server", "gpu01", code=1)
    assert result["error_code"] == "job_not_found"
    assert result["jobs"][0]["status"] is None


def test_wait_trusts_job_results_during_upgrade_but_stops_on_incompatible_rpc(client):
    remote, invoke = client
    worker = {"error_code": "version_mismatch", "reason": "Worker restarting"}
    remote.side_effect = [
        {**response(a="queued"), "worker": worker},
        {**response(a="succeeded"), "worker": worker},
        RemoteWorkerError("version_mismatch", "Upgrade the server CLI"),
    ]
    result, _ = invoke("a", "--server", "gpu01")
    assert result["ok"] and result["all_terminal"]
    failed, _ = invoke("a", "--server", "gpu01", code=1)
    assert failed["error_code"] == "version_mismatch"
    assert failed["pending_run_ids"] == ["a"]


def test_wait_timeout_keeps_completed_jobs_and_the_last_known_status(client, short_timeout):
    remote, invoke = client

    async def slow_watch(target, ids):
        if len(ids) == 2:
            return response(a="succeeded", b="queued")
        if remote.await_count == 2:
            raise ConnectionError("offline")
        await asyncio.Event().wait()

    remote.side_effect = slow_watch
    result, _ = invoke("a", "b", "--server", "gpu01", "--timeout", "1", code=124)
    assert not result["ok"] and not result["all_terminal"]
    assert result["error_code"] == "wait_timeout"
    assert result["pending_run_ids"] == ["b"]
    assert result["jobs"][0]["status"] == "succeeded"
    assert result["jobs"][1]["status"] == "queued"
    assert result["jobs"][1]["observation_error"] == "offline"


def test_wait_rejects_bad_requests_before_contacting_servers(client):
    remote, invoke = client
    for args, code in [(("a",), 1), (("a", "--timeout", "0"), 2), (("../x",), 1)]:
        result, _ = invoke(*args, code=code)
        assert not result["ok"]
    remote.assert_not_called()


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_stopping_wait_reaps_the_current_query(tmp_path, signum):
    # Use the server-local transport with no SSH executable on PATH.
    identity = tmp_path / ".local/share/gpuops/host.json"
    identity.parent.mkdir(parents=True)
    identity.write_text('{"server_id":"local","ssh_host":"local","label":"Local"}')
    command = tmp_path / ".local/bin/gpuops"
    command.parent.mkdir(parents=True)
    command.write_text('#!/bin/sh\necho $$ > "$HOME/query.pid"\nexec /bin/sleep 10\n')
    command.chmod(0o700)
    pid = tmp_path / "query.pid"
    with subprocess.Popen(
        [sys.executable, "-m", "gpuops", "wait", "a", "--server", "local", "--timeout", "6"],
        env={**os.environ, "HOME": str(tmp_path), "PATH": str(command.parent)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        deadline = time.monotonic() + 4
        while not pid.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        process.send_signal(signum)
        out, err = process.communicate(timeout=3)
        assert (process.returncode, out, err) == (128 + signum, b"", b"")
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)


def test_wait_warns_only_for_this_chat_and_server_and_leaves_groups_untouched(client, monkeypatch):
    remote, invoke = client
    remote.return_value = response(a="succeeded")
    monkeypatch.setenv("CODEX_THREAD_ID", "original-chat")
    bg = Background()
    groups, events = bg.group_store(), bg.event_store()

    def register(server, thread="original-chat", resume=True):
        return create_group(
            groups,
            events,
            [RemoteJob(server_id=server, ssh_host=f"lab-{server}", run_id="a")],
            action="compare",
            workspace="/work",
            thread_id=thread,
            resume=resume,
            name=f"{server}-{thread}-{resume}",
        )

    register("gpu01", thread="other-chat")
    register("gpu02")
    register("gpu01", resume=False)
    assert not invoke("a", "--server", "gpu01")[1]
    active = register("gpu01")
    result, err = invoke("a", "--server", "gpu01")
    assert result["existing_followup_ids"] == [active.id]
    assert active.id in err
    assert groups.get(active.id) == active and not events.list()


@pytest.mark.parametrize("outcome", ["changed_after_finish", "offline", "timeout"])
def test_wait_rechecks_early_finishers_and_marks_reused_paths(client, request, outcome):
    if outcome == "timeout":
        request.getfixturevalue("short_timeout")
    remote, invoke = client

    def result(status):
        return {"result": {"path": "/work/metrics.json", "status": status}}

    async def watch_round(target, ids):
        if remote.await_count == 1:
            return {**response(a="succeeded", b="queued"), "observations": {"a": result("updated")}}
        if remote.await_count == 2:
            assert ids == ["b"]
            return {**response(b="succeeded"), "observations": {"b": result("updated")}}
        assert ids == ["a"]
        if outcome == "offline":
            raise ConnectionError("offline")
        if outcome == "timeout":
            await asyncio.Event().wait()
        return {**response(a="succeeded"), "observations": {"a": result(outcome)}}

    remote.side_effect = watch_round
    value, _ = invoke("a", "b", "--server", "gpu01", "--timeout", "1")
    assert value["all_terminal"] and all(row["result_path_reused"] for row in value["jobs"])
    first, second = [row["observation"]["result"] for row in value["jobs"]]
    assert second["status"] == "updated"
    if outcome == "changed_after_finish":
        assert first["status"] == "changed_after_finish"
    else:
        assert first["status"] == "unavailable" and first["previous_status"] == "updated"
    assert remote.await_count == 3
