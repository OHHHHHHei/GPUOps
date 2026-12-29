# Checkpoints and Full Disks

Writing directly over a checkpoint truncates the old file before the new one
is complete. If the disk fills halfway, both versions may be lost. Use these
two protections together. The Worker checks capacity before and during the job.
The training program keeps the old checkpoint until the replacement is ready.
Each protection is optional and works independently.

## Scheduling side

Add `output_disk` to the job's `resources`. This example allows a 10 GiB
checkpoint and 2 GiB of headroom on the filesystem holding `/data/run`.

```json
{
  "resources": {
    "host": "gpu01",
    "output_disk": {"directory": "/data/run", "min_free_mib": 12288}
  }
}
```

Use the existing, writable **remote** directory holding the files, or an
existing parent on the same filesystem. Prefer a subdirectory on the mounted
volume. A bare mount point may still exist on the system disk when the data
disk is missing. GPUOps never creates the directory, deletes checkpoints or
changes the program's output path. With automatic host selection, prepare
the directory on every eligible host. The check runs on the chosen host.

Budget **one additional complete save** including optimizer state and any
concurrent shards, plus headroom. Measure a representative full save when
possible. If the program keeps previous steps, allow for their growth too.
Two jobs requesting 12 GiB each on the same filesystem need 24 GiB available
before both can be admitted, even if they use different directories.

- Read `job.output_disk_at_submission` in the submission response. In a batch,
  read `submissions[].output_disk_at_submission`. An accepted job can wait in
  the queue without taking a GPU. The Worker checks again before allocation.
- Use `gpuops job RUN_ID --json` for the current explanation. If space runs low,
  free space on the reported volume. If the directory is unavailable, check
  the mount and permissions. Once the problem clears the same job can start.
- For a running job, the Web details and `explanation.details.output_disk`
  show the sample. With Mac alerts enabled, five consecutive low readings
  trigger a warning. A missing or inaccessible directory triggers one on the
  first reading. Running jobs keep their GPUs.

This budget coordinates jobs on one Worker using the filesystem device number.
It leaves the space available to other writers. Other hosts, user quotas and
shared pools with separate device numbers can change the actual capacity.
Checks use synchronous filesystem calls, so a stalled network mount can stall
the Worker. Use a responsive local data volume when possible.

## Training side

Copy [the example](../examples/checkpoint.example.py) into the training project,
for example as `checkpoint_saving.py`. It is one file, uses only the standard
library, and does not need GPUOps in the training environment.

```python
from checkpoint_saving import save_checkpoint

state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}
save_checkpoint("/data/run/latest.pt", lambda file: torch.save(state, file))
```

The new checkpoint is written to a temporary file in the same directory, synced,
and then renamed over the old one. If the temporary file or its rename fails
because the disk is full (`ENOSPC`) or a quota is exhausted (`EDQUOT`), the
helper takes the following steps.

1. The temporary file is removed and the old checkpoint stays as it was.
2. One line is printed to stderr with the path and, when known, the size of
   checkpoints at least 1 MiB in size.
3. The call waits `retry_seconds` (30 by default) and tries again, so training
   stays at the same step. After `ENOSPC` it writes again only when the free
   space covers the whole checkpoint. After `EDQUOT` it tries every time,
   because free space does not show the quota.

`save_checkpoint` waits until it succeeds. Pass `timeout=3600` to stop waiting
after an hour and raise the original `OSError`. Use `timeout=0` for one attempt.
Allow more than `retry_seconds` for at least one retry before the deadline.
The timeout does not cut off a write in progress. Ctrl+C, or a signal handler
that raises an exception, ends the wait. For a handler that sets a flag, check
the flag between calls to `try_save_checkpoint`.

Other errors, including ones raised by the callback, propagate to the caller.
After a successful rename the complete new file is already visible. If space
runs out syncing the directory entry, the helper warns on stderr and returns
without rewriting. A system crash could still lose that last rename.

### Requirements

- The callback can run more than once. Build `state` before the call and do not
  change the model until it returns.
- The callback must write to the file object it receives. Savers that accept
  only a path, such as the built-in ones in Hugging Face Trainer or DeepSpeed,
  are not covered.
- The old and new checkpoints exist together during a save, so the disk needs
  room for one additional full checkpoint.
- The process keeps its GPU while it waits.
- A process killed during a write, including by a default `SIGTERM`, can leave
  `.<name>.<random>.tmp` behind. Delete it after the job has ended.

### Multiple GPUs

If rank 0 waits inside `save_checkpoint` while the other ranks wait at a barrier,
they can hit the process group's timeout. Make one attempt at a time and share the
result, so that no collective call lasts longer than one attempt:

```python
import time

import torch
import torch.distributed as dist

from checkpoint_saving import try_save_checkpoint

SAVED, DISK_FULL, FAILED = 0, 1, 2


def save_on_rank_zero(path, state, device, retry_seconds=30.0):
    while True:
        status, failure = SAVED, None
        if dist.get_rank() == 0:
            try:
                if not try_save_checkpoint(path, lambda file: torch.save(state, file)):
                    status = DISK_FULL
            except Exception as error:
                status, failure = FAILED, error
        result = torch.tensor(status, device=device)
        dist.broadcast(result, src=0)
        if failure is not None:
            raise failure
        if result.item() == FAILED:
            raise RuntimeError("rank 0 could not save the checkpoint")
        if result.item() == SAVED:
            return
        time.sleep(retry_seconds)
```

All ranks call it, and `device` is the rank's own GPU when using NCCL. One write
must still finish within the process group's timeout. Unlike `save_checkpoint`,
this loop writes again at every retry without checking free space first.

Collect a full FSDP state on all ranks before calling it. For sharded
checkpoints, each file is replaced safely but the set is not: write every step to
a new directory, and update the pointer to the latest step only after all ranks
have saved.
