"""Copyable, standard-library-only GPU Ops compute emitter and smoke demo."""

from __future__ import annotations

import json
import time


class ComputeEmitter:
    """Emit optional GPUOPS_COMPUTE records to stdout, from rank 0 only.

    Create it when the phase starts. A resumed run creates a new one, so the FLOPs
    and the clock both start at zero. Never restore either from a checkpoint.
    """

    def __init__(self, phase: str, precision: str) -> None:
        self._phase = phase
        self._precision = precision
        self._flops = 0.0
        self._started = time.monotonic()

    def add(self, flops: float) -> None:
        """Add the useful FLOPs that all ranks together completed."""
        self._flops += flops

    def emit(self) -> None:
        """Print the running totals. Call it just before a GPUOPS_PROGRESS report."""
        record = {
            "phase": self._phase,
            "flops": self._flops,
            "elapsed_seconds": time.monotonic() - self._started,
            "timestamp": time.time(),
            "precision": self._precision,
        }
        # GPUOps merges stderr and stdout; a progress bar can leave its line open.
        print(
            "\nGPUOPS_COMPUTE " + json.dumps(record, separators=(",", ":")),
            flush=True,
        )


def linear_training_flops(batch: int, inputs: int, outputs: int) -> int:
    """One linear layer: 2 FLOPs per multiply-add, forward plus a twice as large backward."""
    return 3 * 2 * batch * inputs * outputs


def demo() -> None:
    """Run a tiny no-GPU example that pretends to train one layer on two ranks."""

    world_size = 2
    batches = 60
    report_every = 20
    compute = ComputeEmitter("training", "bf16")
    for completed in range(1, batches + 1):
        time.sleep(0.001)
        compute.add(world_size * linear_training_flops(batch=32, inputs=1024, outputs=1024))
        if completed % report_every == 0:
            compute.emit()


if __name__ == "__main__":
    demo()
