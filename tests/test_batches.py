"""Durable batch identity and recovery without a live server."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from gpuops.batches import local_batches
from gpuops.cli import main
from gpuops.models import JobRecord, JobSpec, JobStatus, utc_now


@pytest.fixture
def lab(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    file = tmp_path / "experiment.json"
    file.write_text(
        JobSpec(
            id="train",
            project="vision",
            command=["private"],
            working_directory="/work",
            resources={"host": "gpu01"},
            metadata={
                "purpose": "Compare losses",
                "revision": "run-v3",
                "variant": "A",
                "seed": "7",
                "result_path": "scores.json",
                "other": "secret",
            },
        ).model_dump_json()
    )

    class Lab:
        records = {}
        calls = []
        interrupt = None
        offline = False

        async def submit(self, target, run_id, spec):
            self.calls.append(("submit", run_id))
            assert run_id not in self.records
            self.records[run_id] = JobRecord(
                run_id=run_id, spec=spec, status="succeeded", exit_code=0, finished_at=utc_now()
            )
            if self.interrupt == len(self.records):
                raise KeyboardInterrupt
            return self.records[run_id]

        async def get_job(self, target, run_id):
            self.calls.append(("get", run_id))
            return self.records.get(run_id)

        async def watch(self, target, ids):
            self.calls.append(("watch", target.server_id))
            if self.offline:
                raise ConnectionError("offline")
            return {
                "worker": {},
                "jobs": {i: self.records[i].model_dump(mode="json") for i in ids},
                "observations": {
                    i: {
                        "result": {
                            "status": "updated",
                            "path": str(
                                Path("/work") / self.records[i].spec.metadata["result_path"]
                            ),
                        }
                    }
                    for i in ids
                    if self.records[i].status == JobStatus.SUCCEEDED
                },
            }

        def invoke(self, *args, code=0):
            assert main([*args, "--json"]) == code
            return json.loads(capsys.readouterr().out)

    lab = Lab()
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", lambda **kwargs: lab)
    return lab, str(file)


def test_staged_comparison_keeps_early_failure_across_timeout_and_subset_success(lab, tmp_path):
    remote, path = lab
    manifest = json.loads(Path(path).read_text())
    for i in range(6):
        destination = f"results/{i}.json"
        manifest["metadata"]["result_path"] = destination
        manifest["command"] = ["evaluate", "--output", destination]
        Path(path).write_text(json.dumps(manifest))
        sent = remote.invoke("submit", path, "--batch", "study", "--server", f"gpu0{1 + i % 2}")
        assert sent["batch_id"] == "study" and sent["count"] == i + 1

    ids = list(remote.records)
    assert len(ids) == 6
    remote.records[ids[0]] = remote.records[ids[0]].model_copy(
        update={"status": JobStatus.FAILED, "exit_code": 7}
    )
    later = {i: remote.records[i] for i in ids[1:]}
    for i, record in later.items():
        remote.records[i] = JobRecord(run_id=i, spec=record.spec)
    remote.calls.clear()
    first = remote.invoke("wait", "--batch", "study", "--fail-fast", code=1)
    assert first["error_code"] == "job_unsuccessful" and not first["all_terminal"]
    assert first["pending_run_ids"] == ids[1:]
    # Do not repeat --fail-fast on a known failure. A time limit ends only the wait.
    timeout = remote.invoke("wait", "--batch", "study", "--timeout", "1", code=124)
    assert timeout["pending_run_ids"] == ids[1:]
    assert timeout["jobs"][0]["exit_code"] == 7
    remote.records.update(later)
    subset = remote.invoke("wait", *timeout["pending_run_ids"], "--fail-fast")
    assert subset["ok"] and len(subset["jobs"]) == 5
    final = remote.invoke("wait", "--batch", "study", code=1)
    assert final["all_terminal"] and final["pending_run_ids"] == []
    assert [r["run_id"] for r in final["jobs"]] == ids
    assert [r["exit_code"] for r in final["jobs"]] == [7, 0, 0, 0, 0, 0]
    assert all("result_path_reused" not in r for r in final["jobs"])
    assert len(remote.calls) == 8
    for i in range(0, len(remote.calls), 2):
        assert sorted(remote.calls[i : i + 2]) == [("watch", "gpu01"), ("watch", "gpu02")]
    assert not (tmp_path / ".local/state/gpuops/followups").exists()


def test_interrupt_after_fourth_remote_acceptance(lab, capsys, tmp_path):
    remote, path = lab
    remote.interrupt = 4
    with pytest.raises(KeyboardInterrupt):
        main(["submit", *([path] * 6), "--json"])
    stderr = capsys.readouterr().err
    batch_id = remote.invoke("batch", "list", "--project", "vision")["batches"][0]["batch_id"]
    assert batch_id in stderr
    plan = local_batches().get(batch_id)
    ids = [item.run_id for item in plan.items]
    assert len(ids) == 6 and list(remote.records) == ids[:4]
    (tmp_path / "experiment.json").unlink()
    snapshot = remote.invoke("batch", batch_id)
    assert snapshot["incomplete_indices"] == [4, 5, 6]
    assert [row["submission_state"] for row in snapshot["jobs"]] == ["accepted"] * 3 + [
        "unknown",
        "not_submitted",
        "not_submitted",
    ]
    assert snapshot["jobs"][3]["status"] == "succeeded"
    assert remote.calls[-1] == ("watch", "gpu01")
    assert remote.invoke("wait", "--batch", batch_id, code=1)["error_code"] == "batch_incomplete"
    assert len(remote.calls) == 5
    remote.calls.clear()
    for _ in range(2):
        resumed = remote.invoke("batch", "resume", batch_id)
        assert [r["run_id"] for r in resumed["submissions"]] == ids
    assert remote.calls == [("get", ids[3]), ("submit", ids[4]), ("submit", ids[5])]
    assert list(remote.records) == ids
    done = remote.invoke("wait", "--batch", batch_id, "--timeout", "1")
    assert done["batch_id"] == batch_id and done["all_terminal"]
    assert [row["run_id"] for row in done["jobs"]] == ids
    assert done["purpose"] == "Compare losses" and done["remote_workspace"]
    assert done["code_revision"] == "run-v3"
    assert all("purpose" not in job and "batch_id" not in job for job in done["jobs"])
    assert all(
        row["observation"]["result"]["status"] == "updated" and row["seed"] == "7"
        for row in done["jobs"]
    )
    assert "secret" not in json.dumps(done) and "private" not in json.dumps(done)
    assert remote.invoke("batch", batch_id)["counts"] == {"succeeded": 6}


def test_append_is_an_explicit_new_submission_and_note_is_local(lab, server_registry):
    remote, path = lab
    for index, server in enumerate(("gpu01", "gpu02"), 1):
        sent = remote.invoke("submit", path, "--batch", "compare", "--server", server)
        assert len(sent["submissions"]) == 1 and sent["count"] == index
        assert sent["submissions"][0]["index"] == index
    server_registry.unlink()
    remote.calls.clear()
    remote.invoke("batch", "resume", "compare")
    assert remote.calls == []
    remote.invoke("batch", "note", "compare", "--summary", "Choose a baseline", "--needs-user")
    snapshot = remote.invoke("batch", "compare")
    assert snapshot["needs_user"] and snapshot["note"] == "Choose a baseline"
    assert snapshot["code_revision"] == "run-v3"
    assert [r["server_id"] for r in snapshot["jobs"]] == ["gpu01", "gpu02"]
    assert [r.spec.metadata["gpuops.batch_index"] for r in remote.records.values()] == ["1", "2"]
    assert sorted(remote.calls) == [("watch", "gpu01"), ("watch", "gpu02")]
    remote.offline = True
    offline = remote.invoke("batch", "compare", code=1)
    assert offline["incomplete_indices"] == [] and offline["unavailable_indices"] == [1, 2]
    assert offline["resume_command"] is None
    assert not remote.invoke("batch", "note", "compare", "--summary", "Use A")["needs_user"]


def test_plan_must_be_durable_before_submission(lab, monkeypatch):
    remote, path = lab
    monkeypatch.setattr("gpuops.batches.atomic_write_bytes", Mock(side_effect=OSError("full")))
    assert remote.invoke("submit", path, path, code=1)["submission_state"] == "not_accepted"
    assert remote.calls == []


def test_invalid_input_is_not_silently_replaced_on_resume(lab):
    remote, path = lab
    result = remote.invoke("submit", path, path + ".missing", code=1)
    batch_id = result["batch_id"]
    assert remote.invoke("batch", "resume", batch_id, code=1)["outcome"] == "partial"
    status = remote.invoke("batch", batch_id)
    assert status["incomplete_indices"] == [2] and status["resume_command"] is None
    assert status["jobs"][1]["error_code"] == "io_error"
    assert len(remote.records) == 1


@pytest.mark.parametrize(
    "args",
    [
        ["batch", "resume"],
        ["batch", "note", "name"],
        ["batch", "list", "other"],
        ["wait", "--batch", "name", "job"],
        ["wait", "--batch", "name", "--server", "gpu01"],
        ["submit", "a", "--batch", "name", "--run-id", "explicit"],
    ],
)
def test_invalid_batch_arguments(lab, args):
    remote, _ = lab
    assert remote.invoke(*args, code=2)["error_code"] == "invalid_argument"
    assert not remote.calls


def test_batch_followup_snapshot_and_native_note(lab, tmp_path, monkeypatch):
    from gpuops.background import Background
    from gpuops.control import RemoteTarget
    from gpuops.followup_groups import apply_group_observations
    from gpuops.recap import _notes

    remote, path = lab
    remote.invoke("submit", path, path, "--batch", "study")
    remote.invoke("batch", "note", "study", "--summary", "Compare B", "--needs-user")
    view = remote.invoke("batch", "study")
    notes, invalid = _notes(view["jobs"], tmp_path / ".local/state/gpuops")
    assert not invalid and notes["vision"][0]["summary"] == "Compare B"
    assert notes["vision"][0]["needs_user"]

    monkeypatch.setattr("gpuops.followup_commands.prepare_delivery", Mock())
    monkeypatch.setattr(Background, "enable_followups_locked", Mock())
    monkeypatch.setenv("CODEX_THREAD_ID", "00000000-0000-4000-8000-000000000001")
    config = tmp_path / "registration.json"
    config.write_text(json.dumps({"batch_id": "study", "action": "Compare results."}))
    group = remote.invoke("followup", "register", str(config))
    shortcut = remote.invoke("followup", "register", "--batch", "study")
    assert shortcut["id"] == group["id"] and shortcut["batch_id"] == "study"
    assert group["job_count"] == 2 and "members" not in group
    remote.invoke("submit", path, "--batch", "study")
    background = Background()
    groups = background.group_store()
    events = background.event_store()
    jobs = {(RemoteTarget("gpu01", "lab-gpu01"), i): job for i, job in remote.records.items()}
    details = {key: {"result": {"status": "stale", "path": "/work/scores.json"}} for key in jobs}
    apply_group_observations(groups, events, jobs, details)
    event = events.list()[0]
    assert len(event.outcomes) == 2
    assert event.outcomes[0]["observation"]["result"]["status"] == "stale"
    assert all(row["result_path_reused"] for row in event.outcomes)
    assert "/work/scores.json" not in event.message
    event.status = "queued"
    events.save(event)
    ack = remote.invoke("followup", "acknowledge", event.id)
    assert ack["batch_id"] == "study" and len(ack["outcomes"]) == 2
    assert "Shared result path" in ack["guidance"]
    assert all(row["result_path_reused"] for row in ack["outcomes"])
    assert ack["outcomes"][0]["observation"]["result"]["status"] == "stale"
    remote.invoke("followup", "complete", event.id, "--summary", "Select seed", "--needs-user")
    assert events.get(event.id).needs_user
    remote.invoke("followup", "resolve", event.id)
    assert not events.get(event.id).needs_user and events.get(event.id).summary == "Select seed"


def test_invalid_inputs_are_visible_but_have_no_remote_job_to_wait_for(lab):
    remote, path = lab
    remote.invoke("submit", path + ".bad", path, "--batch", "mixed", code=1)
    value = remote.invoke("wait", "--batch", "mixed")
    assert value["skipped_indices"] == [1] and len(value["jobs"]) == 1
    observed = remote.invoke("watch", "--batch", "mixed")
    assert observed["batch_id"] == "mixed" and observed["skipped_indices"] == [1]
    assert observed["jobs"][0]["run_id"] == value["jobs"][0]["run_id"]
    remote.invoke("submit", path + ".bad", "--batch", "empty", code=1)
    assert remote.invoke("wait", "--batch", "empty", code=1)["error_code"] == "batch_empty"


def test_older_rejection_cannot_hide_a_later_uncertain_acceptance(lab, monkeypatch):
    from gpuops.control import DefinitiveRemoteSubmissionError

    remote, path = lab
    submit = remote.submit
    watch = remote.watch

    async def rejected(*args):
        raise DefinitiveRemoteSubmissionError("worker_unavailable", "offline")

    async def not_found(target, ids):
        return {"worker": {}, "jobs": dict.fromkeys(ids)}

    monkeypatch.setattr(remote, "submit", rejected)
    monkeypatch.setattr(remote, "watch", not_found)
    response = remote.invoke("submit", path, "--batch", "compare", code=1)
    assert remote.invoke("batch", "compare")["jobs"][0]["submission_state"] == "not_accepted"

    async def lost(target, run_id, spec):
        await submit(target, run_id, spec)
        raise ConnectionError("ack lost")

    async def lookup(target, run_id):
        if run_id in remote.records:
            raise ConnectionError("offline")

    monkeypatch.setattr(remote, "get_job", lookup)
    monkeypatch.setattr(remote, "submit", lost)
    monkeypatch.setattr(remote, "watch", watch)
    remote.invoke(*response["submissions"][0]["recovery_command"][1:-1], code=1)
    row = remote.invoke("batch", "compare")["jobs"][0]
    assert row["status"] == "succeeded" and row["submission_state"] == "unknown"
    assert "error" not in row
    remote.offline = True
    row = remote.invoke("batch", "compare", code=1)["jobs"][0]
    assert row["observation_error"] and row["submission_state"] == "unknown"


def test_broken_progress_pipe_does_not_change_submission_outcome(lab, monkeypatch):
    import sys

    remote, path = lab
    with monkeypatch.context() as patch:
        error_stream = Mock()
        error_stream.write.side_effect = BrokenPipeError()
        patch.setattr(sys, "stderr", error_stream)
        assert main(["submit", path, path, "--json"]) == 0
    assert len(remote.records) == 2


def test_list_survives_unreadable_plan_and_decisions_outlast_window(lab):
    from gpuops.recap import _notes

    remote, path = lab
    remote.invoke("submit", path, "--batch", "pending")
    note = remote.invoke("batch", "note", "pending", "--summary", "Choose seed", "--needs-user")
    remote.invoke("submit", path, "--batch", "pending")
    root = local_batches().directory
    (root / "bad.json").write_text("{")
    listed = remote.invoke("batch", "list", code=1)
    assert listed["invalid_records"] == ["bad"] and len(listed["batches"]) == 1
    notes, invalid = _notes([], root.parent.parent)
    assert invalid == 1 and notes["vision"][0]["at"] == note["note_at"]
    remote.invoke("batch", "note", "pending", "--summary", "Chose seed")
    assert not _notes([], root.parent.parent)[0]


def test_reusing_a_spec_does_not_inherit_old_batch(lab, tmp_path):
    remote, path = lab
    remote.invoke("submit", path, "--batch", "first")
    (tmp_path / "experiment.json").write_text(
        next(iter(remote.records.values())).spec.model_dump_json()
    )
    result = remote.invoke("submit", path, "--full")
    assert "gpuops.batch_id" not in result["job"]["spec"]["metadata"]


def test_batch_round_trip_from_cli_to_worker_with_real_result_files(tmp_path, monkeypatch, capsys):
    """Exercise both sides of the wire. No SSH process, GPU probe or training command."""
    import os
    from datetime import timedelta

    from gpuops.models import JobStatus, LaunchInfo
    from gpuops.ssh import SSHResult
    from gpuops.transport import SshWorkerTransport
    from gpuops.worker.rpc import WorkerRpc

    monkeypatch.setenv("HOME", str(tmp_path))
    worker = WorkerRpc(
        tmp_path / "worker", server_id="gpu01", readiness_probe=lambda: (True, "ready")
    )
    methods = []

    class InMemorySSH:
        async def run_command(self, host, command, *, stdin=b"", timeout_seconds=0):
            methods.append(json.loads(stdin)["method"])
            return SSHResult(host, 0, json.dumps(worker.handle_json(stdin)), "", 0.001)

    transport = SshWorkerTransport(ssh=InMemorySSH())
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", lambda **kw: transport)

    def cli(*args):
        code = main([*args, "--json"])
        value = json.loads(capsys.readouterr().out)
        assert code == 0, value
        return value

    paths = []
    for variant in ("current", "older", "missing", "overwritten"):
        file = tmp_path / f"{variant}.json"
        file.write_text(
            JobSpec(
                id=variant,
                project="evaluation",
                command=["true"],
                working_directory=str(tmp_path),
                resources={"host": "gpu01"},
                metadata={"variant": variant, "result_path": f"{variant}.tsv"},
            ).model_dump_json()
        )
        paths.append(str(file))
    sent = cli("submit", *paths)
    assert methods == ["submit"] * 4
    batch = sent["batch_id"]
    assert cli("batch", batch)["counts"] == {"queued": 4}
    end = utc_now()
    for item, offset in zip(sent["submissions"], [-5, -120, None, 5], strict=True):
        run = item["run_id"]
        record = worker.queue.get(run)
        if offset is not None:
            result = tmp_path / record.spec.metadata["result_path"]
            result.write_text("metric\t0.9\n")
            os.utime(result, (end.timestamp() + offset,) * 2)
        worker.queue.lease(
            run,
            server_id="gpu01",
            gpu_indices=[0],
            worker_id="fixture",
            ttl=timedelta(seconds=30),
            expected_revision=record.revision,
        )
        worker.queue.transition(run, JobStatus.STARTING)
        worker.queue.transition(
            run,
            JobStatus.RUNNING,
            launch=LaunchInfo(pid=999999, started_at=end - timedelta(seconds=10)),
        )
        worker.queue.transition(run, JobStatus.SUCCEEDED, exit_code=0, now=end)

    expected = ["updated", "stale", "missing", "changed_after_finish"]
    for value in (cli("batch", batch), cli("wait", "--batch", batch, "--timeout", "8")):
        assert [row["observation"]["result"]["status"] for row in value["jobs"]] == expected
    cli("batch", "note", batch, "--summary", "Check source of older file", "--needs-user")
    recap = cli("recap", "--project", "evaluation", "--server", "gpu01")
    assert recap["totals"]["counts"] == {"succeeded": 4}
    assert recap["totals"]["issues"] == 3
    assert recap["projects"][0]["needs_user"] == 1
    assert {job["batch_id"] for job in recap["projects"][0]["jobs"]} == {batch}
    assert methods[4:] == ["watch", "watch", "watch", "recap"]
    row = cli("job", sent["submissions"][0]["run_id"])
    assert methods[8:] == ["show"]
    assert row["explanation"]["details"]["observation"]["result"]["status"] == "updated"
