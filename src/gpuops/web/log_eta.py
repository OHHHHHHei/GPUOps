"""Web-only, short-lived log sampling and progress estimates."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from gpuops.control import RemoteTarget
from gpuops.monitor.service import ServerResult
from gpuops.ssh import SSHClient
from gpuops.web.progress import estimate, unknown

SAMPLE_SCRIPT = Path(__file__).with_name("_log_sample.py").read_text()
OVERVIEW_REFRESH_SECONDS = 30
# A queue poll can finish while the overview is still sampling over SSH.
JOB_LOG_MAX_AGE_SECONDS = 60


class LogEtaCollector:
    def __init__(self, *, ssh: SSHClient | None = None, timeout_seconds: float = 5.0):
        self.ssh = ssh or SSHClient()
        self.timeout_seconds = timeout_seconds
        self._cache: dict[RemoteTarget, tuple[float, list[dict], dict]] = {}
        self._lock = asyncio.Lock()

    async def estimates(self, results: list[ServerResult]) -> dict[str, dict[int, dict]]:
        async with self._lock:
            rows = await asyncio.gather(*(self._host(result) for result in results))
        return dict(rows)

    def _current(self, target: RemoteTarget) -> dict | None:
        cached = self._cache.get(target)
        if not cached or time.monotonic() - cached[0] > JOB_LOG_MAX_AGE_SECONDS:
            return None
        return cached[2]

    def managed_content(self, target: RemoteTarget, run_id: str) -> str | None:
        """Read the local ETA cache. A verified managed process has one console path."""
        sample = self._current(target)
        if sample:
            for process in sample["processes"]:
                if (
                    process.get("run_id") == run_id
                    and not process.get("error")
                    and process["paths"]
                ):
                    return sample["logs"][process["paths"][0]].get("content")
        return None

    def managed_processes(self, target: RemoteTarget) -> dict[tuple[int, int], str]:
        """Only map GPU processes whose launch receipt identified a managed run."""
        sample = self._current(target)
        if not sample:
            return {}
        return {
            (p["pid"], p["start_time_ticks"]): p["run_id"]
            for p in sample["processes"]
            if p.get("run_id") and not p.get("error") and p.get("start_time_ticks") is not None
        }

    def cached_job_estimate(
        self, target: RemoteTarget, run_id: str, *, now: float, newer_than: float
    ) -> dict | None:
        """Only use rows attributed to a launch receipt by the overview sampler."""
        sample = self._current(target)
        if not sample or sample.get("sampled_at", 0) <= newer_than:
            return None
        # Multiple GPU processes may belong to one distributed run.
        matches = (
            _process_estimate(sample, process, now)
            for process in sample["processes"]
            if process.get("run_id") == run_id and not process.get("error") and process["paths"]
        )
        return max(matches, key=_estimate_rank, default=None)

    async def _host(self, result: ServerResult) -> tuple[str, dict[int, dict]]:
        server = result.server.id
        target = RemoteTarget(server, result.server.ssh_host)
        requests_by_pid = {
            process["pid"]: {"pid": process["pid"], "start_time_ticks": process["start_time_ticks"]}
            for gpu in (result.data or {}).get("gpus", [])
            if not (gpu.get("error") or gpu.get("error_code"))
            for process in gpu.get("processes") or []
            if process.get("pid") and process.get("start_time_ticks") is not None
        }
        requests = sorted(requests_by_pid.values(), key=lambda value: value["pid"])[:32]
        if not result.online or not requests:
            self._cache.pop(target, None)
            return server, {}
        cached = self._cache.get(target)
        if (
            cached is None
            or cached[1] != requests
            or time.monotonic() - cached[0] >= OVERVIEW_REFRESH_SECONDS
        ):
            try:
                script = "import json\nREQUESTS = json.loads(" + repr(json.dumps(requests)) + ")\n"
                script += SAMPLE_SCRIPT + "\nprint(json.dumps(collect(REQUESTS)))\n"
                response = await self.ssh.run_python(
                    result.server.ssh_host, script, timeout_seconds=self.timeout_seconds
                )
                if response.returncode != 0:
                    raise ValueError("log sampling failed")
                sample = json.loads(response.stdout)
            except Exception:
                sample = {"processes": [], "logs": {}}
            self._cache[target] = (time.monotonic(), requests, sample)
        sample = self._cache[target][2]
        estimates = {request["pid"]: unknown("日志采样暂不可用") for request in requests}
        for process in sample["processes"]:
            if process.get("error"):
                estimates[process["pid"]] = unknown("进程已变化或无法读取")
                continue
            estimates[process["pid"]] = _process_estimate(sample, process, time.time())
        return server, estimates


def _process_estimate(sample: dict, process: dict, now: float) -> dict:
    candidates = []
    for path in process["paths"]:
        try:
            candidates.append(estimate(sample, process, path, now=now))
        except (ValueError, OverflowError):
            candidates.append(unknown("无法解析日志中的进度数值"))
    if candidates:
        return max(candidates, key=_estimate_rank)
    return unknown(
        "日志路径不可读取" if process.get("discovery_errors") else "未找到可读的训练日志"
    )


def _estimate_rank(value: dict) -> tuple:
    return (
        value.get("format") == "gpuops_progress",
        value.get("end_at") is not None,
        value.get("scope") == "training",
        value.get("observed_at", ""),
    )
