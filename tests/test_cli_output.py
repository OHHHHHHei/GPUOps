"""Output size and decision-critical facts, independent of a model tokenizer."""

import json
from argparse import Namespace

import pytest

from gpuops.cli import main
from gpuops.cli_output import control_view, monitor, outcomes_view, recap_view
from gpuops.core.queue import QueueStore
from gpuops.followups import Followup, completion_message
from gpuops.models import JobRecord, JobSpec
from gpuops.watch import job_outcome


def fixture_job():
    return JobRecord(
        run_id="run-00",
        spec=JobSpec(
            id="experiment",
            project="sample",
            command=["train", "long-argument" * 1000],
            runtime={"environment": {"API_KEY": "private-env"}},
            working_directory="/work",
            metadata={
                "private": "private-metadata",
                "seed": "10",
                "revision": "run-v3",
                "workload": "inference",
            },
        ),
    )


def test_cancellation_is_visible_only_on_affected_runs(tmp_path):
    queue = QueueStore(tmp_path)
    original = queue.enqueue(fixture_job().spec, run_id="one")
    cancelled = queue.request_cancel(original.run_id, reason="use new baseline")
    expected = {
        "cancel_reason": "use new baseline",
        "cancel_requested_at": cancelled.model_dump(mode="json")["finished_at"],
    }
    for command in ("cancel", "job"):
        for record in (original, cancelled):
            view = control_view(Namespace(command=command), {"job": record.model_dump(mode="json")})
            if record is original:
                assert not expected.keys() & view["job"].keys()
            else:
                assert expected.items() <= view["job"].items()
                assert "failure_reason" not in view["job"]
    payload = {"jobs": [job_outcome("gpu01", "one", cancelled), job_outcome("gpu01", "two", None)]}
    for command in ("batch", "wait"):
        stopped, unknown = control_view(Namespace(command=command), payload)["jobs"]
        assert expected.items() <= stopped.items()
        assert unknown["status"] is None and not expected.keys() & unknown.keys()


def test_submit_and_job_hide_manifest_but_preserve_disk_warning_and_blocker():
    record = fixture_job().model_dump(mode="json")
    record["output_disk_at_submission"] = {"status": "low", "free_bytes": 0}
    full = {
        "run_id": "run-00",
        "server_id": "s",
        "submission_state": "accepted",
        "durable": True,
        "journal_warning": "disk full",
        "job": record,
    }
    receipt = control_view(Namespace(command="submit"), full)
    assert receipt["job"] == {
        "status": "queued",
        "output_disk_at_submission": record["output_disk_at_submission"],
    }
    assert receipt["journal_warning"] == "disk full" and receipt["run_id"] == "run-00"
    assert len(json.dumps(receipt)) < 300
    assert control_view(Namespace(command="submit", full=True), full) == full

    detail = {
        "server_id": "s",
        "job": record,
        "explanation": {
            "code": "insufficient_output_space",
            "waiting": True,
            "message": "disk full",
            "next_action": "free_disk_space",
            "details": {"output_disk": {"free_bytes": 0}},
        },
    }
    view = control_view(Namespace(command="job"), detail)
    assert view["explanation"] == detail["explanation"]
    assert view["job"]["spec"]["metadata"] == {"seed": "10"}
    assert view["job"]["workload"] == "inference"
    assert view["job"]["code_revision"] == "run-v3" and "revision" not in view["job"]
    assert "long-argument" not in json.dumps(view) and "private" not in json.dumps(view)
    assert "private-env" in json.dumps(detail)


def test_status_hides_process_commands_and_keeps_unknown_capacity():
    card = {
        "index": 0,
        "memory.total": 40000,
        "memory.used": 100,
        "utilization.gpu": 0,
        "idle": False,
        "processes": [{"cmdline": "private" * 1000}],
        "group_memory": [{"boot_id": "private"}],
        "capacity": {"available_memory_mib": None},
        "error": "sample incomplete",
    }
    hosts = [
        {
            "server": {"id": "a", "ssh_host": "private"},
            "online": True,
            "worker": {"ready": False, "reason": "stopped"},
            "data": {"gpus": [card]},
        }
    ]
    result = monitor(hosts)[0]
    assert result["worker"]["reason"] == "stopped"
    gpu = result["data"]["gpus"][0]
    assert gpu["process_count"] == 1 and gpu["utilization.gpu"] == 0 and gpu["idle"] is False
    assert gpu["capacity"]["available_memory_mib"] is None and gpu["error"]
    assert len(json.dumps(result)) < 500 and "private" not in json.dumps(result)


@pytest.mark.parametrize(
    ("flags", "size"),
    [
        ([], 65536),
        (["--json"], 4096),
        (["--json", "--full"], 65536),
        (["--json", "--tail-bytes", "17"], 17),
    ],
)
def test_log_budget_and_explicit_range(monkeypatch, capsys, flags, size):
    compact = "--json" in flags and "--full" not in flags

    async def rpc(self, target, method, params):
        expected = {"run_id": "test", "tail_bytes": size}
        if compact:
            expected["filter_telemetry"] = True
        assert method == "logs" and params == expected
        return {
            "run_id": "test",
            "content": "故障\n" * 2,
            "source": "/private",
            "console_incomplete": True,
            "truncated": True,
            "modified_at": None,
            "sampled_at": 1,
            "utc_offset_seconds": 0,
            **({"hidden_reports": 2} if compact else {}),
        }

    monkeypatch.setattr("gpuops.transport.SshWorkerTransport._rpc", rpc)
    monkeypatch.setattr(
        "gpuops.cli.select_client_targets", lambda _: [Namespace(id="a", ssh_host="example")]
    )
    assert main(["logs", "test", "--server", "a", *flags]) == 0
    raw = capsys.readouterr().out
    if "--json" not in flags:
        assert raw == "故障\n" * 2
        return
    assert len(raw.splitlines()) == 1
    result = json.loads(raw)
    assert result["content"] == "故障\n" * 2
    assert result["truncated"] and result["console_incomplete"]
    assert result.get("hidden_reports") == (2 if compact else None)
    assert ("source" in result) == ("--full" in flags)


def test_compact_phase_comparison_limits_large_lists_without_mutating_full_reports():
    phases = [{"phase": str(i), "flops": i} for i in range(300)]
    report = {"phases": phases, "gpu_count": 1}
    job = {
        "job": fixture_job().model_dump(mode="json"),
        "explanation": {"details": {"compute": report}},
    }
    batch = {"jobs": [{"run_id": "demo", "metrics": {"compute": report}}]}
    one = control_view(Namespace(command="job"), job)["explanation"]["details"]["compute"]
    many = control_view(Namespace(command="batch"), batch)["jobs"][0]["metrics"]["compute"]
    for result in (one, many):
        assert result["omitted_phases"] == 268
        assert result["phases"] == phases[-32:]
    assert (
        len(
            control_view(Namespace(command="batch", full=True), batch)["jobs"][0]["metrics"][
                "compute"
            ]["phases"]
        )
        == 300
    )
    assert "omitted_phases" not in report


def test_validation_errors_keep_field_paths_without_echoing_inputs(tmp_path, capsys):
    spec = fixture_job().spec.model_dump(mode="json")
    path = tmp_path / "job.json"
    invalid = {
        **spec,
        "sensitive-key": "sensitive-data" * 300,
        "resources": {"gpus": [0, "sensitive-input"], "sensitive-option": 1},
        "runtime": {"environment": {"sensitive-name": "sensitive-value"}},
        "metadata": {"sensitive-label": 10},
    }
    path.write_text(json.dumps(invalid))
    assert main(["validate", str(path), "--json"]) == 2
    raw = capsys.readouterr().out
    result = json.loads(raw)
    assert "sensitive" not in raw
    assert "resources.gpus.1" in result["error"]
    allowed = {
        tuple(e["loc"]): e["allowed"]
        for e in result["validation_errors"]
        if e["type"] == "extra_forbidden"
    }
    assert "metadata" in allowed[()] and "gpu_count" in allowed["resources",]
    assert main(["validate", str(path)]) == 2
    text = capsys.readouterr().err
    assert "gpu_count" in text and "sensitive" not in text
    assert {(tuple(e["loc"]), e["type"]) for e in result["validation_errors"]} == {
        ((), "extra_forbidden"),
        (("resources",), "extra_forbidden"),
        (("resources", "gpus", 1), "int_parsing"),
        (("metadata",), "string_type"),
        (("runtime", "environment"), "value_error"),
    }
    del spec["command"][1:]
    path.write_text(json.dumps(spec))
    assert main(["validate", str(path), "--json"]) == 0
    assert "private" not in capsys.readouterr().out
    assert main(["validate", str(path), "--json", "--full"]) == 0
    assert "private-env" in capsys.readouterr().out


def test_recaps_limit_rows_across_projects_without_hiding_activity_or_totals():
    jobs = [
        dict(
            run_id=f"r{i}",
            server_id="a",
            project="experiment",
            status="failed",
            created_at="0",
            finished_at="1",
            issues=["failed"],
            gpu_seconds=300,
            purpose="compare",
        )
        for i in range(15)
    ]
    running = dict(
        jobs[0],
        project="latest",
        status="running",
        finished_at=None,
        issues=[],
        observation={"result": {"status": "pending"}},
    )

    def group(rows):
        return {"project": rows[0]["project"], "count": len(rows), "jobs": rows, "notes": []}

    projects = [group(jobs), group([running])]
    projects[1]["notes"] = [
        {"id": "n", "source": "batch", "summary": "长" * 2000, "needs_user": True, "at": "now"}
    ]
    payload = {
        "projects": projects,
        "totals": {"count": 16},
        "partial": True,
        "errors": [{"error": "offline"}],
    }
    first = recap_view(payload, 0, 10)
    assert first["totals"] == payload["totals"] and first["errors"] == payload["errors"]
    failed, active = first["projects"]
    assert failed["count"] == 15 and len(failed["jobs"]) == 9
    assert active["jobs"][0]["result"] == "pending"
    assert active["notes"][0]["summary_truncated"] and active["notes"][0]["needs_user"]
    assert failed["purpose"] == "compare" and "purpose" not in failed["jobs"][0]
    next_page = recap_view(payload, first["next_offset"], 10)
    assert next_page["next_offset"] is None
    seen = failed["jobs"] + next_page["projects"][0]["jobs"]
    assert len(seen) == 15 and {r["run_id"] for r in seen} == {r["run_id"] for r in jobs}
    assert len(projects[1]["notes"][0]["summary"]) == 2000


def test_wait_metadata_deduplication_preserves_distinct_and_unavailable_results():
    rows = [
        {
            "run_id": f"r{i}",
            "status": "succeeded",
            "exit_code": 0,
            "remote_workspace": "/work",
            "result_path": "result.json",
            "result_path_reused": True,
            "observation": {
                "result": {"path": "/work/result.json", "status": "updated", "message": "updated"}
            },
        }
        for i in range(2)
    ]
    rows[1]["observation"]["result"].update(
        status="unavailable", previous_status="updated", message="timeout"
    )
    short = outcomes_view(rows)
    a, b = short["jobs"]
    assert short["remote_workspace"] == "/work" and "remote_workspace" not in a
    assert "result_path" not in a and a["observation"]["result"]["path"] == "/work/result.json"
    assert a["result_path_reused"] and "message" not in a["observation"]["result"]
    assert b["observation"] == rows[1]["observation"]
    assert "result_path" in rows[0] and "message" in rows[0]["observation"]["result"]
    rows[1] = {
        "run_id": "r1",
        "status": None,
        "result_path": "other",
        "observation_error": "offline",
    }
    view = outcomes_view(rows)
    assert "remote_workspace" not in view and view["jobs"][0]["remote_workspace"] == "/work"
    assert view["jobs"][1] == rows[1]


def test_unfinished_wait_only_repeats_identity_status_and_exceptions():
    rows = [
        {
            "run_id": f"run-{i}",
            "server_id": "gpu01",
            "status": status,
            "remote_workspace": "/long/experiment/path",
            "purpose": "compare settings " * 12,
            "variant": "foo",
            "seed": "123",
            "observation": {
                "result": {"status": "pending", "path": f"/long/result/path/{i}"},
            },
        }
        for i, status in enumerate(["queued", "running", "running", "succeeded", "failed", None])
    ]
    rows[1]["observation"]["health"] = {"status": "active", "message": "training"}
    rows[2]["observation"]["health"] = {"status": "waiting_for_space", "message": "disk"}
    rows[3].update(exit_code=0, console_incomplete=True)
    rows[3]["observation"]["result"]["status"] = "changed_after_finish"
    rows[4].update(exit_code=9, failure_reason="out of memory")
    rows[5].update(observation_error="offline", result_path_reused=True)
    payload = {
        "all_terminal": False,
        "pending_run_ids": ["run-0", "run-1", "run-2", "run-5"],
        "error_code": "wait_timeout",
        "jobs": rows,
    }
    view = control_view(Namespace(command="wait"), payload)
    a, b, c, d, e, f = view["jobs"]
    assert view["pending_run_ids"] == payload["pending_run_ids"]
    assert set(a) == set(b) == {"run_id", "server_id", "status"}
    assert c["observation"]["health"] == rows[2]["observation"]["health"]
    assert d["console_incomplete"] and d["exit_code"] == 0
    assert d["observation"]["result"]["status"] == "changed_after_finish"
    assert e["failure_reason"] == "out of memory" and e["exit_code"] == 9
    assert f["status"] is None and f["observation_error"] == "offline"
    assert f["result_path_reused"] and f["observation"]["result"]["path"] == "/long/result/path/5"
    assert control_view(Namespace(command="wait", full=True), payload) == payload
    assert rows[0]["variant"] == "foo"
    assert control_view(Namespace(command="batch"), payload)["jobs"][0]["seed"] == "123"


def test_per_job_delivery_is_independent_of_sibling_count():
    job = fixture_job()
    event = Followup(
        run_id=job.run_id,
        server_id="a",
        ssh_host="example",
        thread_id="thread",
        workspace="/work",
        action="Report metrics",
        job=job,
        mode="per_job",
        outcomes=[job_outcome("a", job.run_id, job)],
    )
    first = completion_message(event)
    event.outcomes.extend(job_outcome("a", f"sibling-{i}", job) for i in range(100))
    assert first == completion_message(event)
    assert "first_receipt=true" in first and "followup acknowledge" in first
    assert "private" not in first and "long-argument" not in first
    event.mode = "all_terminal"
    event.action = "Analyze carefully. " * 1000
    event.context = {"report": "private" * 1000}
    message = completion_message(event)
    assert len(message.splitlines()) == 2 and len(message) < 200
    assert "101 queued" in message and message.count(event.id) == 1
    assert not any(value in message for value in ("private", "sibling-", "/work", "Analyze"))
    assert event.outcomes[-1]["remote_workspace"] == "/work"


@pytest.mark.parametrize(
    "args",
    [
        ["recap", "--limit", "0"],
        ["followup", "list", "--offset", "-1"],
        ["followup", "list", "--run-id", "x", "--limit", "3"],
        ["batch", "compare", "--limit", "3"],
        ["batch", "list", "--full", "--limit", "3"],
    ],
)
def test_bad_page_requests_fail_before_querying(args, capsys):
    assert main([*args, "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error_code"] == "invalid_argument"
