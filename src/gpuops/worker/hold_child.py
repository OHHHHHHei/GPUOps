"""Hold one CUDA allocation until the Worker closes the pipe or time runs out."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys

from gpuops.worker.cuda_check import open_cuda_device

MAX_HOLD_SECONDS = 30 * 60
CUDA_ERROR_OUT_OF_MEMORY = 2


def hold_memory(uuid: str, memory_mib: int) -> int:
    driver, device = open_cuda_device(uuid)
    # A different user could have started a job since the last Worker sample.
    try:
        processes = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        print("无法核实显卡进程，已停止占卡请求", flush=True)
        return 1
    if processes.stdout.strip():
        print("显卡上已有计算进程，已停止占卡请求", flush=True)
        return 1

    context = ctypes.c_void_p()
    code = driver.cuCtxCreate_v2(ctypes.byref(context), 0, device)
    if code:
        print(f"无法创建 CUDA 上下文（错误 {code}）", flush=True)
        return 1
    try:
        pointer = ctypes.c_uint64()
        size = ctypes.c_size_t(memory_mib << 20)
        code = driver.cuMemAlloc_v2(ctypes.byref(pointer), size)
        if code:
            if code == CUDA_ERROR_OUT_OF_MEMORY:
                print("显存不足，请为 CUDA 上下文留出余量", flush=True)
            else:
                print(f"显存分配失败（CUDA 错误 {code}）", flush=True)
            return 1
        print("ready", flush=True)
        os.read(0, 1)  # A release request and EOF on Worker exit both end the hold.
        return 0
    finally:
        # This context owns the entire allocation.
        driver.cuCtxDestroy_v2(context)


def main() -> int:
    try:
        uuid, memory_arg, seconds_arg = sys.argv[1:]
        memory_mib, seconds = int(memory_arg), int(seconds_arg)
        if not (0 < memory_mib <= sys.maxsize >> 20 and 0 < seconds <= MAX_HOLD_SECONDS):
            raise ValueError
    except ValueError:
        print("显存须为正整数 MiB，占卡时长须为 1 至 1800 秒", flush=True)
        return 2

    # The kernel deadline includes initialization and survives a stuck Worker.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(seconds)
    try:
        return hold_memory(uuid, memory_mib)
    except (OSError, AttributeError, RuntimeError):
        print("无法初始化 CUDA 或核实目标显卡", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
