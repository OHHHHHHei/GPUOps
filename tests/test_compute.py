"""FLOP/s and MFU are derived only from what the program reports."""

import json
import runpy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from gpuops import __version__
from gpuops.compute import PEAK_TFLOPS, parse_record
from gpuops.models import Allocation, JobSpec, JobStatus, LaunchInfo
from gpuops.worker.rpc import RPC_API_VERSION, WorkerRpc
from gpuops.worker.sampling import CACHE_NAME, CachedGpuProbe

NOW = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
STARTED = NOW - timedelta(hours=1)
RTX_3090 = "NVIDIA GeForce RTX 3090"


def line(*, ago=0, **changes):
    value = {
        "phase": "training",
        "flops": 7.1e16,  # 35.5 TFLOP/s over 2000 seconds.
        "elapsed_seconds": 2000,
        "timestamp": NOW.timestamp() - ago,
        "precision": "bf16",
        **changes,
    }
    return "GPUOPS_COMPUTE " + json.dumps(value)


def progress(current=20, *, ago=0):
    value = {
        "phase": "training",
        "current": current,
        "total": 100,
        "elapsed_seconds": 3600 - ago,
        "timestamp": NOW.timestamp() - ago,
    }
    return "GPUOPS_PROGRESS " + json.dumps(value)


class Host:
    """The real queue, console log, sampler cache and RPC, without a GPU."""

    def __init__(self, root, *, cards=1, shared=False):
        self.root = root
        self.rpc = WorkerRpc(
            root, server_id="gpu01", clock=lambda: NOW, readiness_probe=lambda: (True, "ready")
        )
        spec = JobSpec.model_validate(
            {
                "id": "train",
                "project": "demo",
                "command": ["python", "train.py"],
                "working_directory": "/tmp",
                "resources": {"gpu_count": cards, "exclusive": not shared, "memory_mib": 1000},
            }
        )
        self.rpc.queue.enqueue(spec, run_id="run", now=STARTED)
        allocation = Allocation(
            server_id="gpu01",
            gpu_indices=list(range(cards)),
            gpu_uuids={index: f"GPU-{index}" for index in range(cards)},
            worker_id="worker",
            lease_token="token",
            leased_at=STARTED,
            lease_expires_at=NOW,
        )
        launch = LaunchInfo(pid=1, started_at=STARTED)
        self.rpc.queue.transition("run", JobStatus.LEASED, allocation=allocation, now=STARTED)
        self.rpc.queue.transition("run", JobStatus.STARTING, now=STARTED)
        self.rpc.queue.transition("run", JobStatus.RUNNING, launch=launch, now=STARTED)
        self.sample({f"GPU-{index}": RTX_3090 for index in range(cards)})

    def sample(self, models, *, at=NOW, server_id="gpu01"):
        """Write the cache that the sampler publishes."""
        cards = list(enumerate(models.items()))
        value = {
            "snapshot": {
                "server_id": server_id,
                "sampled_at": at.isoformat(),
                "gpus": [{"index": i, "uuid": uuid, "idle": False} for i, (uuid, _) in cards],
            },
            "previous": None,
            "data": {
                # A failed sample keeps the card but has no name.
                "gpus": [
                    {"index": i, "uuid": uuid, **({"name": name} if name else {})}
                    for i, (uuid, name) in cards
                ],
                "collected_at": at.isoformat(),
            },
            "error_code": None,
        }
        (self.root / CACHE_NAME).write_text(json.dumps(value))

    def details(self, *lines):
        directory = self.rpc.logs_directory / "run"
        directory.mkdir(exist_ok=True)
        (directory / "console.log").write_text("\n".join(lines))
        response = self.rpc.handle(
            {
                "api_version": RPC_API_VERSION,
                "release": __version__,
                "method": "show",
                "params": {"run_id": "run", "explain": True},
            }
        )
        assert response["ok"], response
        json.dumps(response, ensure_ascii=False, allow_nan=False).encode()
        return response["result"]["explanation"]["details"]

    def compute(self, *lines):
        return self.details(*lines).get("compute")


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path)


def test_one_card(host):
    assert host.compute(line()) == {
        "phase": "training",
        "observed_at": NOW.isoformat(),
        "elapsed_seconds": 2000,
        "precision": "bf16",
        "gpu_count": 1,
        "tflops_per_second": 35.5,
        "tflops_per_second_per_gpu": 35.5,
        "gpu_models": [RTX_3090],
        "peak_tflops": 71,
        "mfu_percent": 50,
    }


def test_two_cards_count_the_total_once_even_if_every_rank_prints_it(tmp_path):
    shown = Host(tmp_path, cards=2).compute(line(), line(), line())
    assert shown["tflops_per_second"] == 35.5
    assert shown["tflops_per_second_per_gpu"] == 17.75
    assert (shown["gpu_count"], shown["gpu_models"]) == (2, [RTX_3090])
    assert (shown["peak_tflops"], shown["mfu_percent"]) == (142, 25)


@pytest.mark.parametrize(
    ("precision", "peak"), [("fp32", 35.6), ("tf32", 35.6), ("fp16", 71), ("bf16", 71)]
)
def test_the_peak_follows_the_precision(host, precision, peak):
    shown = host.compute(line(flops=1.78e16, precision=precision))
    assert (shown["peak_tflops"], shown["mfu_percent"]) == (peak, pytest.approx(890 / peak, 1e-3))


def test_a_resumed_session_replaces_the_earlier_totals(host):
    before = line(ago=1000, flops=9e16)
    after = line(flops=7.1e15, elapsed_seconds=200)
    # The new session has not done any work yet.
    started = line(flops=0, elapsed_seconds=0)
    assert host.compute(before, started)["tflops_per_second"] == 45
    shown = host.compute(before, started, after)
    assert (shown["tflops_per_second"], shown["elapsed_seconds"]) == (35.5, 200)


def test_a_clock_restored_from_a_checkpoint_is_rejected(host):
    assert host.compute(line(elapsed_seconds=3600)) != {"issue": "invalid_record"}
    assert host.compute(line(elapsed_seconds=7200)) == {"issue": "invalid_record"}


def test_shared_cards_keep_the_whole_card_as_the_denominator(tmp_path):
    shown = Host(tmp_path, shared=True).compute(line())
    assert shown["allows_sharing"] is True
    assert shown["mfu_percent"] == 50


@pytest.mark.parametrize(
    ("models", "precision", "issue"),
    [
        ({"GPU-0": RTX_3090, "GPU-9": RTX_3090}, "bf16", "gpu_unknown"),  # Card replaced.
        ({"GPU-0": RTX_3090, "GPU-1": None}, "bf16", "gpu_unknown"),
        ({}, "bf16", "gpu_unknown"),
        ({"GPU-0": RTX_3090, "GPU-1": RTX_3090 + " Ti"}, "bf16", "peak_unknown"),
        ({"GPU-0": RTX_3090, "GPU-1": RTX_3090}, "fp8", "peak_unknown"),
    ],
)
def test_an_unknown_denominator_leaves_only_the_rate(tmp_path, models, precision, issue):
    host = Host(tmp_path, cards=2)
    host.sample(models)
    shown = host.compute(line(precision=precision))
    assert (shown["issue"], shown["tflops_per_second"]) == (issue, 35.5)
    assert not {"mfu_percent", "peak_tflops"} & shown.keys()
    assert ("gpu_models" in shown) == (issue == "peak_unknown")


def test_an_impossible_mfu_is_flagged_and_not_capped(host):
    shown = host.compute(line(flops=2.84e17))
    assert (shown["mfu_percent"], shown["issue"]) == (200, "above_peak")


@pytest.mark.parametrize("last", [line()[:60], line(flops=-1), line(ago=-60), "loss=0.5"])
def test_a_damaged_last_line_keeps_the_previous_report(host, last):
    assert (
        host.compute("\x1b[0m" + line(ago=20), last)["observed_at"]
        == (NOW - timedelta(seconds=20)).isoformat()
    )


def test_missing_invalid_and_empty_reports_are_told_apart(host):
    assert host.compute("loss=0.5", progress(), "see GPUOPS_COMPUTE {}") is None
    # Written just before this run started.
    assert host.compute(line(ago=3630, elapsed_seconds=1)) == {"issue": "invalid_record"}
    assert host.compute(line(flops=1e300, elapsed_seconds=1e-300)) == {"issue": "invalid_record"}
    for empty in (line(flops=0), line(elapsed_seconds=0)):
        shown = host.compute(empty)
        assert shown["issue"] == "no_work_reported"
        assert "tflops_per_second" not in shown


@pytest.mark.parametrize(
    "changes",
    [
        {"flops": True},
        {"flops": "1e15"},
        {"flops": float("nan")},
        {"flops": 10**400},
        {"elapsed_seconds": -1},
        {"timestamp": 1e300},
        {"phase": ""},
        {"phase": "\ud800"},
        {"precision": None},
        {"precision": "x" * 21},
        {"loss": 0.5},
    ],
)
def test_malformed_records_are_rejected(changes):
    assert parse_record(line()) is not None
    assert parse_record(line(**changes)) is None


def test_progress_and_its_eta_do_not_change(host):
    reports = [progress(10, ago=100), progress(20)]
    alone = host.details(*reports)
    assert alone["progress"]["eta_seconds"] == 800
    assert "compute" not in alone
    for lines in ([line(ago=100), reports[0], line(), reports[1]], [*reports, line()]):
        with patch.object(host.rpc, "_read_console", wraps=host.rpc._read_console) as read:
            both = host.details(*lines)
        assert read.call_count == 1  # One log read serves every detail.
        assert both.pop("compute")["mfu_percent"] == 50
        assert both == alone


@pytest.mark.parametrize("status", [JobStatus.SUCCEEDED, JobStatus.FAILED])
def test_an_ended_job_keeps_its_average(host, status):
    host.rpc.queue.transition("run", status, now=NOW - timedelta(minutes=5))
    late = line(flops=1e10)  # A leftover child wrote this after the job ended.
    assert host.compute(line(ago=400), late)["tflops_per_second"] == 35.5


def test_models_come_from_the_uuid_in_the_latest_valid_sample(host):
    probe = CachedGpuProbe(host.root, "gpu01", clock=lambda: NOW)
    # The Worker may be stopped. A card's identity does not expire with its sample.
    host.sample({"GPU-7": "Other", "GPU-0": RTX_3090}, at=NOW - timedelta(days=1))
    assert probe.gpu_models() == {"GPU-7": "Other", "GPU-0": RTX_3090}
    assert host.compute(line())["mfu_percent"] == 50
    host.sample({"GPU-0": RTX_3090}, server_id="gpu02")
    assert probe.gpu_models() == {}
    (host.root / CACHE_NAME).write_text("{")
    assert probe.gpu_models() == {}
    unhealthy = {"server_id": "gpu01", "sampled_at": NOW.isoformat(), "healthy": False}
    (host.root / CACHE_NAME).write_text(
        json.dumps(
            {"snapshot": {**unhealthy, "error": "x"}, "data": None, "error_code": "discovery"}
        )
    )
    assert probe.gpu_models() == {}
    assert host.compute(line())["issue"] == "gpu_unknown"


def test_the_example_emitter_reports_totals_since_its_start(capsys, monkeypatch):
    example = Path(__file__).resolve().parents[1] / "examples/compute.example.py"
    names = runpy.run_path(str(example))
    clock = 1000.0
    monkeypatch.setattr("time.monotonic", lambda: clock)
    monkeypatch.setattr("time.time", lambda: NOW.timestamp())
    compute = names["ComputeEmitter"]("training", "bf16")
    print("\rtraining: 10/100", end="")
    clock += 10
    compute.add(2e12)
    compute.add(3e12)
    compute.emit()
    record = parse_record(capsys.readouterr().out.splitlines()[-1])
    assert record is not None
    assert (record.flops, record.elapsed_seconds, record.precision) == (5e12, 10, "bf16")
    # A multiply and an add for each weight, forward and twice that backward.
    assert names["linear_training_flops"](batch=8, inputs=64, outputs=32) == 6 * 8 * 64 * 32


def test_documented_peaks_match_the_table():
    text = (Path(__file__).resolve().parents[1] / "docs/COMPUTE.md").read_text()
    for model, peaks in PEAK_TFLOPS.items():
        row = " | ".join([model, *(f"{peaks[p]:g}" for p in ("fp32", "tf32", "fp16", "bf16"))])
        assert f"| {row} |" in text
