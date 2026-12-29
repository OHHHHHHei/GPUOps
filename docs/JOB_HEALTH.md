# Job Health and Result Files

A running job can be quiet because it is evaluating, waiting for disk space, or
stuck. The Worker collects local evidence and returns it with the job. This is
read-only information: it sends no notification, signals no process, and does
not change the job status, queue, or GPU allocation.

## Where to read it

- `show` with `explain=true`: `explanation.details.observation`
- `watch`: top-level `observations`, keyed by run ID

```json
{
  "health": {
    "status": "possibly_stalled",
    "message": "No CPU activity or new log output for 24 minutes.",
    "observed_at": "2026-12-26T08:24:00Z",
    "last_activity_at": "2026-12-26T08:00:00Z"
  },
  "result": {
    "path": "/data/run/metrics.json",
    "status": "pending",
    "message": "The job has not updated the result yet.",
    "modified_at": null,
    "size_bytes": null
  }
}
```

`health` appears only while the job is `running`. `result` appears only when
the job declares `metadata.result_path`. `health_history` appears when a
suspicious status was seen, and remains after the job ends. A job with none of
these has no observation.
Treat an unrecognized status as unknown.

## Health

The Worker and `job` use the same [progress format](PROGRESS.md#record-format).
A malformed report, including a counter above its declared total, counts
as log activity. It cannot advance a valid step or produce an ETA.

| Status | Evidence |
| --- | --- |
| `active` | Recent CPU use, log output, progress, or GPU use on an exclusive card. |
| `waiting_for_space` | The last log line says a checkpoint was not saved, or the job is quiet and its `output_disk` is low or unavailable. |
| `possibly_stalled` | Nothing happened for 20 minutes, or reported progress stopped advancing. |
| `possibly_not_exiting` | The main process exited and its children stayed quiet for 5 minutes, or the job stayed quiet for 20 minutes after progress reached its total. |
| `unknown` | There is no current Worker sample, or not enough evidence. |

The Worker samples about once a minute. It adds the CPU time of the job's own
processes, including children that start another session, as `torchrun` does.
At least 5% of one CPU core counts as activity. This also works when several
jobs share a GPU. Card utilization cannot be assigned to one of them, so it
counts only for exclusive jobs, from 5%.

[Progress records](PROGRESS.md) are optional and make the result more precise.
Progress counts as stopped after 30 minutes, or five times the longest gap
between earlier advances still in the log tail, whichever is longer. Repeating
the same count is not progress. Other log output after the last record counts
as a sign that the job moved on.

[The checkpoint example](CHECKPOINTS.md) prints the `Checkpoint not saved:` line
used for `waiting_for_space`, and another line once the save succeeds.

These statuses are hints. Check the log before acting:

- A long download, a remote API call, or a deliberate sleep uses little CPU and
  can look stalled. Printing a line from time to time avoids this.
- A stuck program that keeps a CPU or an exclusive GPU busy looks active unless
  it reports progress.
- Processes started outside the job's process tree, such as an existing Ray
  cluster, are not counted.
- CPU history starts again when the Worker restarts, so silence takes another
  20 minutes to report.

## Health history

To review a warning later, read `health_history` in the same observation:

```json
{
  "health_history": [
    {
      "status": "possibly_stalled",
      "message": "No CPU activity or new log output for 20 minutes.",
      "observed_at": "2026-12-26T08:20:00Z"
    },
    {
      "status": "active",
      "message": "The job has recent activity. Progress is not reported.",
      "observed_at": "2026-12-26T08:41:00Z"
    }
  ]
}
```

The Worker adds an entry when a job enters `waiting_for_space`,
`possibly_stalled` or `possibly_not_exiting`, switches between them, or becomes
active again. `message` is the evidence at that moment, so the length of an
episode is the time until the next entry or the end of the job. If the last
entry is suspicious, no recovery was seen before the job ended.

A recovery suggests a false alarm, but a job can also recover after someone
freed space or intervened. `unknown` is not recorded, and a Worker restart
does not count as recovery. A change shorter than one sample can be missed.

The latest eight entries are kept in `runs/RUN_ID/health.json` in the Worker's
state directory. The file is written only on a change. If writing fails, the
Worker tries again with the next sample while the job runs. A missing or
damaged file only removes the history from the response.

## Result files

Declare one file or directory when submitting:

```json
{"metadata": {"result_path": "outputs/metrics.json"}}
```

A relative path starts at `working_directory`. `~` and environment variables
are not expanded.

| Status | Meaning |
| --- | --- |
| `pending` | The job has not finished and has not updated the path. |
| `updated` | Last modified between the start and finish of this run. A running job may still be writing it. |
| `changed_after_finish` | Last modified after this run finished, perhaps by another run. Do not attribute it to this job. |
| `missing` | The job ended, and the path is absent or the directory is empty. |
| `stale` | The job ended, and the path is older than this run. |
| `not_run` | The job ended without starting. |
| `unavailable` | The path is invalid or unreadable, has too many entries, or could not be checked within three seconds. |

GPUOps reads only the modification time and size. It never opens the file, so
`updated` does not mean the content is complete or correct. For a directory it
uses the newest direct entry and does not search subdirectories. A directory
with more than 1,000 entries is `unavailable`, because a partial scan could miss
the newest one. Prefer one summary file written at the end.

Give each run, including reruns, its own path. Update the program's actual
output and `metadata.result_path` together. Two different worktrees can
still write to the same absolute path. The `result_path_reused` flag compares
only the jobs in one query. For earlier runs, use `recap` with a window that
covers them and check provenance separately. If a second round writes to the same `metrics.json`,
the first round becomes `changed_after_finish` and its original result is gone.
If two runs overlap and share a path, both can show `updated`.

The check compares timestamps on the GPU server and allows no tolerance:

- Some filesystems store whole seconds or coarser times. A write in the same
  second as the start can look older than the run and become `stale`. A write
  just after the finish can look like part of the run.
- Linux file times can trail the clock by several milliseconds, so a file
  written immediately after launch can also look older.
- The finish time is when the Worker recorded the end, usually a few seconds
  after the process exits and later if the Worker was stopped. Changes in that
  gap still count as `updated`.

A copy that preserves the original modification time looks `stale`. On network
storage, a clock that differs from the GPU server can also shift the result.
