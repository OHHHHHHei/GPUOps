from __future__ import annotations

import select
import signal
import subprocess
import sys
from unittest.mock import Mock

import pytest

from gpuops.worker import hold_child


@pytest.mark.parametrize(
    "args",
    [["4", "1801"], ["4", "0"], ["0", "60"], [str(1 << 44), "60"], ["invalid", "30"]],
)
def test_invalid_request_rejected_before_cuda(monkeypatch, capsys, args) -> None:
    monkeypatch.setattr(sys, "argv", ["hold_child", "GPU-example", *args])
    monkeypatch.setattr(hold_child.signal, "alarm", lambda _: pytest.fail("unexpected timer"))
    monkeypatch.setattr(hold_child, "open_cuda_device", lambda _: pytest.fail("unexpected CUDA"))
    assert hold_child.main() == 2
    assert "ready" not in capsys.readouterr().out


@pytest.fixture
def idle_gpu(monkeypatch):
    driver = Mock()
    driver.cuCtxCreate_v2.return_value = 0
    monkeypatch.setattr(hold_child, "open_cuda_device", lambda _: (driver, 7))
    query = Mock(return_value=subprocess.CompletedProcess([], 0, b""))
    monkeypatch.setattr(subprocess, "run", query)
    return driver, query


@pytest.mark.parametrize(
    "error",
    [
        None,
        OSError("not installed"),
        subprocess.TimeoutExpired("nvidia-smi", 3),
        subprocess.CalledProcessError(1, "nvidia-smi"),
    ],
)
def test_busy_or_unreadable_gpu_never_creates_context(idle_gpu, capsys, error) -> None:
    driver, query = idle_gpu
    query.side_effect = error
    query.return_value.stdout = b"42\n"
    assert hold_child.hold_memory("GPU-example", 8192) == 1
    assert query.call_args.args[0] == [
        "nvidia-smi",
        "-i",
        "GPU-example",
        "--query-compute-apps=pid",
        "--format=csv,noheader,nounits",
    ]
    assert query.call_args.kwargs["timeout"] == 3
    assert query.call_args.kwargs["check"]
    driver.cuCtxCreate_v2.assert_not_called()
    assert ("已有计算进程" if error is None else "无法核实") in capsys.readouterr().out


def test_allocation_failure_does_not_hold_less_or_signal_ready(idle_gpu, capsys) -> None:
    driver, _ = idle_gpu
    driver.cuMemAlloc_v2.return_value = hold_child.CUDA_ERROR_OUT_OF_MEMORY
    assert hold_child.hold_memory("GPU-example", 22528) == 1
    driver.cuMemAlloc_v2.assert_called_once()
    assert driver.cuMemAlloc_v2.call_args.args[1].value == 22528 * 1024 * 1024
    driver.cuCtxDestroy_v2.assert_called_once()
    output = capsys.readouterr().out
    assert "显存不足" in output and "ready" not in output


@pytest.mark.parametrize("release", ["input", "eof", "timeout"])
def test_hold_lifetime_with_real_worker_pipe(release) -> None:
    code = """
from unittest.mock import Mock
from gpuops.worker import hold_child
driver = Mock()
driver.cuCtxCreate_v2.return_value = 0
driver.cuMemAlloc_v2.return_value = 0
hold_child.open_cuda_device = lambda _: (driver, 7)
hold_child.subprocess.run = Mock(return_value=Mock(stdout=b""))
assert hold_child.main() == 0
driver.cuCtxDestroy_v2.assert_called_once()
"""
    seconds = "1" if release == "timeout" else "1800"
    with subprocess.Popen(
        [sys.executable, "-c", code, "GPU-example", "8192", seconds],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        start_new_session=True,
    ) as child:
        try:
            assert select.select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline() == b"ready\n"
            assert child.poll() is None
            if release == "input":
                child.stdin.write(b"x")
                child.stdin.flush()
            elif release == "eof":
                child.stdin.close()
            assert child.wait(timeout=5) == (-signal.SIGALRM if release == "timeout" else 0)
        finally:
            if child.poll() is None:
                child.kill()
