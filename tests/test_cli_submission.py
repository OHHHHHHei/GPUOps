from __future__ import annotations

import errno
import json

import pytest

from gpuops.cli import main
from gpuops.control import RemoteTarget, SubmissionJournal
from gpuops.models import JobRecord, JobSpec, utc_now


@pytest.fixture
def submission_context(tmp_path, monkeypatch):
    journal = SubmissionJournal(tmp_path / "journal")
    monkeypatch.setattr("gpuops.control.SubmissionJournal", lambda _path: journal)
    spec = JobSpec(
        id="simple",
        project="tests",
        command=["true"],
        working_directory="/work",
        resources={"host": "gpu01", "gpus": [0, 1]},
    )
    manifest = tmp_path / "job.json"
    manifest.write_text(spec.model_dump_json())
    return journal, spec, manifest


def test_submit_exposes_output_disk_warning_per_manifest(submission_context, monkeypatch, capsys):
    _, spec, manifest = submission_context
    disk = {"directory": "/data/out", "min_free_mib": 5120}
    check = {**disk, "required_mib": 10240, "free_bytes": 0, "status": "low", "error": None}
    payload = spec.model_dump(mode="json")
    payload["resources"]["output_disk"] = disk
    manifest.write_text(json.dumps(payload))

    class Transport:
        async def submit(self, target, run_id, spec):
            assert spec.resources.output_disk.directory == "/data/out"
            return JobRecord(run_id=run_id, spec=spec, output_disk_at_submission=check)

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    assert main(["submit", str(manifest), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["job"]["output_disk_at_submission"] == check
    assert main(["submit", str(manifest), str(manifest), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["submissions"]
    assert len(rows) == 2
    for row in rows:
        assert row["output_disk_at_submission"] == check
        assert row["submission_state"] == "accepted" and "job" not in row


def test_lost_ack_is_accepted_and_targeted_retry_does_not_resubmit(
    submission_context, monkeypatch, capsys
):
    _journal, _spec, manifest = submission_context

    class Transport:
        jobs = {}
        submissions = []

        async def get_job(self, target, run_id):
            return self.jobs.get(run_id)

        async def submit(self, target, run_id, spec):
            self.submissions.append((target.server_id, run_id))
            self.jobs[run_id] = JobRecord(run_id=run_id, spec=spec)
            raise ConnectionError("acknowledgement lost")

    transport = Transport()
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", lambda: transport)
    assert main(["submit", str(manifest), "--run-id", "one-run", "--json"]) == 0
    accepted = json.loads(capsys.readouterr().out)
    assert accepted["submission_state"] == "accepted"
    assert accepted["run_id"] == "one-run"
    assert main(["reconcile", "one-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == "one-run"
    assert transport.submissions == [("gpu01", "one-run")]


def test_unknown_submission_has_identity_and_recovery_command(
    submission_context, monkeypatch, capsys
):
    journal, _spec, manifest = submission_context

    class Transport:
        async def get_job(self, target, run_id):
            raise ConnectionError("SSH unavailable")

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    assert main(["submit", str(manifest), "--run-id", "uncertain", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["submission_state"] == "unknown"
    assert payload["run_id"] == "uncertain"
    assert payload["server_id"] == "gpu01"
    assert payload["error_code"]
    assert payload["recovery_command"] == ["gpuops", "reconcile", "uncertain", "--json"]
    assert journal.get("uncertain") is not None


def test_pending_list_recovers_saved_identity_without_transport(
    submission_context, monkeypatch, capsys
):
    journal, spec, _manifest = submission_context
    journal.create_pending(
        run_id="before-client-exit",
        target=RemoteTarget("gpu01", "lab-gpu01"),
        request_spec=spec,
        frozen_spec=spec,
        now=utc_now(),
    )
    before = (journal.directory / "before-client-exit.json").read_bytes()

    def no_transport():
        pytest.fail("listing pending submissions must not construct or call a transport")

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", no_transport)
    assert main(["reconcile", "--list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["pending"][0]["run_id"] == "before-client-exit"
    assert payload["pending"][0]["server_id"] == "gpu01"
    assert (journal.directory / "before-client-exit.json").read_bytes() == before


def test_targeted_reconcile_ignores_other_pending_entries(submission_context, monkeypatch, capsys):
    journal, spec, _manifest = submission_context
    for run_id in ("chosen", "leave-pending"):
        journal.create_pending(
            run_id=run_id,
            target=RemoteTarget("gpu01", "lab-gpu01"),
            request_spec=spec,
            frozen_spec=spec,
            now=utc_now(),
        )
    calls = []

    class Transport:
        async def get_job(self, target, run_id):
            calls.append(("get", run_id))
            return None

        async def submit(self, target, run_id, frozen):
            calls.append(("submit", run_id))
            return JobRecord(run_id=run_id, spec=frozen)

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    assert main(["reconcile", "chosen", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["submission_state"] == "accepted"
    assert {run_id for _action, run_id in calls} == {"chosen"}
    assert [entry.run_id for entry in journal.list_pending()] == ["leave-pending"]


@pytest.mark.parametrize(
    "arguments",
    [
        ["status", "--server", "unknown"],
        ["submit"],
        ["reconcile", "one-run", "--list"],
        ["status", "--timeout", "0"],
    ],
)
def test_invalid_cli_arguments_still_produce_json(arguments, capsys):
    assert main([*arguments, "--json"]) == 2
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["error_code"] == "invalid_argument"
    assert captured.err == ""


def test_invalid_manifest_never_reports_accepted(submission_context, capsys):
    _journal, _spec, manifest = submission_context
    manifest.write_text('{"id":"incomplete"}')
    assert main(["submit", str(manifest), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "invalid_manifest"
    assert any(
        item["loc"] == ["command"] and item["type"] == "missing"
        for item in payload["validation_errors"]
    )
    assert payload["submission_state"] == "not_accepted"


def test_definitive_rejection_retains_structured_reason(submission_context, monkeypatch, capsys):
    from gpuops.transport import RemoteSubmissionRejected

    _journal, _spec, manifest = submission_context

    class Transport:
        async def get_job(self, target, run_id):
            return None

        async def submit(self, target, run_id, spec):
            raise RemoteSubmissionRejected("worker_unavailable", "worker is stopped")

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    assert main(["submit", str(manifest), "--run-id", "rejected", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["submission_state"] == "not_accepted"
    assert payload["error_code"] == "worker_unavailable"
    assert payload["run_id"] == "rejected"
    assert payload["server_id"] == "gpu01"


@pytest.mark.parametrize("count", [1, 2])
def test_local_journal_failure_before_send_returns_identity_and_not_accepted(
    submission_context, monkeypatch, capsys, count
):
    journal, _spec, manifest = submission_context

    class Transport:
        async def submit(self, target, run_id, spec):
            pytest.fail("cannot submit before the journal is saved")

    def disk_full(**kwargs):
        raise OSError(errno.ENOSPC, "local disk full")

    monkeypatch.setattr(journal, "create_pending", disk_full)
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    assert main(["submit", *([str(manifest)] * count), "--json"]) == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    rows = payload["submissions"] if count > 1 else [payload]
    assert len({row["run_id"] for row in rows}) == count
    assert not journal.list_pending()
    for row in rows:
        assert row["run_id"] and row["server_id"] == "gpu01"
        assert row["submission_state"] == "not_accepted"
        assert row["error_code"] == "io_error"
        assert "recovery_command" not in row
        if count > 1:
            assert row["run_id"] in captured.err
        else:
            assert not captured.err


def test_local_journal_failure_does_not_hide_remote_acceptance(
    submission_context, monkeypatch, capsys
):
    journal, _spec, manifest = submission_context

    class Transport:
        async def get_job(self, target, run_id):
            return None

        async def submit(self, target, run_id, spec):
            return JobRecord(run_id=run_id, spec=spec)

    def disk_full(*args, **kwargs):
        raise OSError("local disk full")

    monkeypatch.setattr(journal, "mark_accepted", disk_full)
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    assert main(["submit", str(manifest), "--run-id", "accepted", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["submission_state"] == "accepted"
    assert "local disk full" in payload["journal_warning"]
    assert payload["run_id"] == "accepted"


def test_repeated_new_submits_remain_distinct_experiments(submission_context, monkeypatch, capsys):
    _journal, _spec, manifest = submission_context
    calls = []

    class Transport:
        async def get_job(self, target, run_id):
            pytest.fail("a fresh submission needs no separate lookup")

        async def submit(self, target, run_id, spec):
            calls.append(run_id)
            return JobRecord(run_id=run_id, spec=spec)

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    for _ in range(2):
        assert main(["submit", str(manifest), "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["submission_state"] == "accepted"
    assert len(set(calls)) == 2


def test_batch_preserves_order_and_recovers_only_the_unconfirmed_run(
    submission_context, monkeypatch, capsys
):
    journal, spec, first = submission_context
    second = first.with_name("second.json")
    spec.resources.host = "gpu02"
    second.write_text(spec.model_dump_json())
    calls = []
    saved = {}

    class Transport:
        async def submit(self, target, run_id, spec):
            if calls:
                assert f"[{len(saved)}/3]" in capsys.readouterr().err
            calls.append(("submit", target.server_id, run_id))
            saved[run_id] = JobRecord(run_id=run_id, spec=spec)
            if target.server_id == "gpu02":
                raise ConnectionError("ack lost")
            return saved[run_id]

        async def get_job(self, target, run_id):
            calls.append(("get", target.server_id, run_id))
            if len(calls) == 3:
                raise ConnectionError("offline")
            return saved[run_id]

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    files = [str(first), str(second), str(first)]
    assert main(["submit", *files, "--email", "off", "--json"]) == 1
    captured = capsys.readouterr()
    response = json.loads(captured.out)
    assert response["outcome"] == "partial" and not response["ok"]
    rows = response["submissions"]
    assert captured.err.strip() == "[3/3] accepted"
    assert [r["file"] for r in rows] == files
    assert [r["submission_state"] for r in rows] == ["accepted", "unknown", "accepted"]
    assert all("job" not in r for r in rows)
    assert len(saved) == 3
    assert all(record.spec.metadata["gpuops.email"] == "off" for record in saved.values())
    pending = rows[1]["run_id"]
    assert [entry.run_id for entry in journal.list_pending()] == [pending]
    assert main(rows[1]["recovery_command"][1:]) == 0
    assert json.loads(capsys.readouterr().out)["run_id"] == pending
    assert [(op, host) for op, host, _ in calls] == [
        ("submit", "gpu01"),
        ("submit", "gpu02"),
        ("get", "gpu02"),
        ("submit", "gpu01"),
        ("get", "gpu02"),
    ]


def test_batch_validation_and_shared_options(submission_context, monkeypatch, capsys):
    journal, spec, manifest = submission_context
    received = []

    class Transport:
        async def submit(self, target, run_id, spec):
            received.append(target.server_id)
            return JobRecord(run_id=run_id, spec=spec)

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    for argv in [["-", "-"], [str(manifest), str(manifest), "--run-id", "shared"]]:
        assert main(["submit", *argv, "--json"]) == 2
        assert json.loads(capsys.readouterr().out)["error_code"] == "invalid_argument"
    assert not received and not journal.list_pending()
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO(spec.model_dump_json()))
    assert main(["submit", "-", str(manifest), "--server", "gpu02", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "success"
    assert received == ["gpu02", "gpu02"]
    manifest.write_text("{}")
    assert main(["submit", str(manifest), str(manifest) + ".missing", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["outcome"] == "failed"
    assert [row["error_code"] for row in result["submissions"]] == ["invalid_manifest", "io_error"]


def test_email_override_is_saved_with_existing_metadata(submission_context, monkeypatch, capsys):
    journal, spec, manifest = submission_context
    spec.metadata = {"research_question": "baseline"}
    manifest.write_text(spec.model_dump_json())
    records = {}

    class Transport:
        async def get_job(self, target, run_id):
            return records.get(run_id)

        async def submit(self, target, run_id, spec):
            records[run_id] = JobRecord(run_id=run_id, spec=spec)
            return records[run_id]

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    assert main(["submit", str(manifest), "--run-id", "silent", "--email", "off", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["submission_state"] == "accepted"
    assert journal.get("silent").frozen_spec.metadata["gpuops.email"] == "off"
    assert records["silent"].spec.metadata == {
        "research_question": "baseline",
        "gpuops.email": "off",
    }
    # An explicit default and an omitted override have the same idempotent submission identity.
    for options, manifest_policy in (
        ([], None),
        (["--email", "default"], "default"),
        ([], "default"),
    ):
        raw = spec.model_dump(mode="json")
        if manifest_policy:
            raw["metadata"]["gpuops.email"] = manifest_policy
        manifest.write_text(json.dumps(raw))
        assert main(["submit", str(manifest), "--run-id", "ordinary", *options, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["submission_state"] == "accepted"
    assert records["ordinary"].spec.metadata == {"research_question": "baseline"}


def test_corrupt_existing_journal_does_not_mean_manifest_rejected(
    submission_context, monkeypatch, capsys
):
    journal, _spec, manifest = submission_context
    (journal.directory / "prior-run.json").write_text('{"state":"accepted"}')
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", lambda: object())

    assert main(["submit", str(manifest), "--run-id", "prior-run", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["submission_state"] == "unknown"
    assert payload["error_code"] == "invalid_state"
    assert payload["run_id"] == "prior-run"


@pytest.mark.parametrize(
    "key,allowed",
    [
        ("gpuops.email", ["default", "off"]),
        ("workload", ["training", "evaluation", "inference", "other"]),
    ],
)
def test_unsupported_new_options_are_definitively_rejected(
    submission_context, monkeypatch, capsys, key, allowed
):
    journal, spec, manifest = submission_context
    spec.metadata[key] = "sensitive-option"
    manifest.write_text(spec.model_dump_json())
    assert main(["validate", str(manifest), "--json"]) == 2
    validation = json.loads(capsys.readouterr().out)
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", lambda: object())
    assert main(["submit", str(manifest), "--run-id", "new-run", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["submission_state"] == "not_accepted"
    assert payload["error_code"] == validation["error_code"] == "unsupported_option"
    assert payload["validation_errors"] == validation["validation_errors"]
    (issue,) = payload["validation_errors"]
    assert issue["loc"] == ["metadata", key] and issue["type"] == "enum"
    assert issue["allowed"] == allowed
    assert "sensitive-option" not in json.dumps(payload)
    assert journal.get("new-run") is None


def test_invalid_run_id_is_rejected_before_submission(submission_context, monkeypatch, capsys):
    _journal, _spec, manifest = submission_context
    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", lambda: object())
    assert main(["submit", str(manifest), "--run-id", "../bad", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "invalid_argument"
    assert payload["submission_state"] == "not_accepted"
    assert "recovery_command" not in payload


def test_submission_server_override_and_version_rejection(submission_context, monkeypatch, capsys):
    from gpuops.transport import RemoteWorkerError

    _journal, _spec, manifest = submission_context
    calls = []

    class Transport:
        async def get_job(self, target, run_id):
            calls.append((target.server_id, run_id))
            raise RemoteWorkerError("version_mismatch", "upgrade the Worker")

        async def submit(self, *args):
            pytest.fail("a version mismatch must not submit a job")

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    assert (
        main(["submit", str(manifest), "--server", "gpu02", "--run-id", "new-release", "--json"])
        == 1
    )
    response = json.loads(capsys.readouterr().out)
    assert response["error_code"] == "version_mismatch"
    assert response["submission_state"] == "not_accepted"
    assert calls == [("gpu02", "new-release")]


def test_auto_submission_preserves_version_mismatch(submission_context, monkeypatch, capsys):
    from gpuops.transport import RemoteWorkerError

    journal, spec, manifest = submission_context
    spec.resources.host = "auto"
    manifest.write_text(spec.model_dump_json())

    class Transport:
        async def inspect(self, target):
            raise RemoteWorkerError("version_mismatch", f"upgrade {target.server_id}")

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport", Transport)
    assert main(["submit", str(manifest), "--run-id", "blocked", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_code"] == "version_mismatch"
    assert payload["submission_state"] == "not_accepted"
    assert "upgrade gpu01" in payload["error"] and "upgrade gpu02" in payload["error"]
    assert journal.get("blocked") is None
