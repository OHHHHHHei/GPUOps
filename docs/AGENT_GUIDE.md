# GPUOps Agent Guide

Use GPUOps from any terminal Agent that can run commands and parse JSON. The
CLI is the integration surface; a Codex skill is optional. Install the CLI with
the [project setup](https://github.com/OHHHHHHei/GPUOps/blob/main/README.md#install), then read
[CLI contract](CLI_CONTRACT.md) for versioning, result shapes, and exit behavior.
Use `gpuops version --json` on the current control client to identify it before
integrating. The control client and every server must run the same release.
On `version_mismatch`, compare the reported versions and check for a rolling
upgrade. Update an older client first. Deploy from a current client only to
an older server within an authorized upgrade. Resume interrupted waits with
the original IDs when versions match. A failed query leaves work on the server.

Submission validates the manifest and checks Worker readiness automatically.
Once an experiment is authorized and its code, environment, and data are ready
on an authorized server, submit it with automatic GPU allocation. Choosing a
currently idle GPU ID is not a separate approval step.

On the control machine, use the installed `gpuops` command from any directory.
In a development checkout, use `uv run gpuops`. On an installed compute server,
use `~/.local/bin/gpuops` as the Worker Unix account from any experiment directory.
The shorter command works when `~/.local/bin` is on `PATH`; installation does
not configure that `PATH` entry.

## Normal Workflow

| Operation | Command | Read this result |
| --- | --- | --- |
| Inspect resources | `gpuops status --json` | Each server's GPU data and `worker.ready`. |
| Submit | `gpuops submit job.json --json` | Save `run_id`; confirm `submission_state: accepted`. |
| Submit a batch | `gpuops submit baseline.json candidate.json --json` | Inspect every entry of `submissions[]`, including on exit 1. |
| Wait in this process | `gpuops wait RUN_ID ... --json` | Run once per group, without a time limit by default. Read all `jobs[]` even on failure. |
| Check selected jobs | `gpuops watch RUN_ID ... --json` | Read `jobs[].status` and `allocated_gpus`. Add `--until-change` only when a change calls for action. |
| Inspect active work | `gpuops queue --json` | Active summaries in `servers[].jobs` and per-server errors. |
| Inspect completed work | `gpuops history --json` | Recent terminal summaries in `jobs`, plus `next_cursor`. |
| Understand a job | `gpuops job RUN_ID --json` | `job.status`, `explanation.code`, `next_action` and any blocker message. |
| Read output | `gpuops logs RUN_ID --json` | Bounded console tail; a queued job may have no log yet. |
| Cancel managed work | `gpuops cancel RUN_ID --reason TEXT --json` | Inspect `cancel_requested_at` and `cancel_reason`. Check for a terminal state. |

To connect a server, run `gpuops server add SSH_ALIAS --json` on the control
machine. GPUOps reuses a ready installation of the same release, starts a
stopped Worker, and installs the locally installed package when the server has
no installation or runs a different release. It waits for readiness before
creating a registration; failure creates no new registry entry. An existing remote
`host.json` preserves its server ID; otherwise the SSH alias becomes the ID.
Read `server.id` from the result and `gpuops server list --json` for the current
fleet. A fresh installation has an empty registry at
`~/.config/gpuops/servers.json`.

Codex users can install the Agent skill with
`gpuops skill install --json` for the current account, or
`gpuops skill install --server ID --json` for a registered server's SSH account.
The default destination is `~/.codex/skills/gpu-infra`; if `CODEX_HOME` is set in
the target command environment, it is `$CODEX_HOME/skills/gpu-infra`. Other
terminal Agents use this guide and the CLI directly.

To disconnect a server, use `gpuops server remove ID --json`. It refuses active
managed jobs, then stops the Worker and removes the local registration while
preserving the remote installation, history, and experiment data. Add
`--server ID` to queries when you want a narrower scope.

`status` exits zero when GPU collection succeeds; check each server's
`worker.ready` for scheduling readiness. GPU data stays visible when a Worker
fails, and one offline server does not hide the other servers' results.

Command defaults depend on where the CLI runs. The control machine selects all
registered servers for unqualified `status`, `doctor`, `queue`, `history`, and `fleet`.
For `job`, `logs` and `cancel`, a saved submission goes straight to its
configured destination. An offline destination stays authoritative. Only a
missing local record triggers a fleet search. An installed
server selects only the identity persisted in `~/.local/share/gpuops/host.json` for those
commands, even when the Worker is stopped or the current directory changes.
`--server` explicitly selects another server and requires its configured peer
SSH connection.

On `destination_changed` verify the current server mapping before using
`--server`. For `submission_unconfirmed` check the job on the intended server
before cancelling explicitly. Reconciliation can submit a missing job.

The current server is contacted through the same fixed JSON RPC locally under
the Worker Unix account; GPUOps does not SSH back to itself. The manifest's
`resources.host` selects the destination, including a peer with working SSH;
`submit --server ID` overrides it. `resources.host: "auto"` considers all
registered servers from the control machine but only the current server by
default when invoked from an installed server. Reconciliation follows the destination already frozen in the
local submission journal, even when it falls outside the current default query
scope.

When there is only one candidate host (the normal server-local case), `auto`
queues on that host without requiring a GPU sample. Explicit-host submission
works the same way. Worker readiness is still required; actual GPU allocation
waits for two reliable idle samples. Multi-host automatic placement needs fresh
GPU evidence to choose a host. `status`, `doctor`, and job explanations read the
Worker's shared sample, so repeating them is cheap.

## Keep tool output small

`gpuops version --json` identifies the CLI contract. With `gpuops.cli/v2`,
use the default summary first. Scope searches by server, project, batch or
run ID. Page `recap`, `batch list` and `followup list` with `--limit` and
`--offset` while `next_offset` is non-null. Use the same filters.
Use `--full` on a specific job, event or server to inspect details.
For process ownership, use `gpuops status --server ID --full --json`.

Use `gpuops schema job --json` for the local manifest schema. On rejection,
check `validation_errors` for the field location and allowed values.

The default JSON log tail is 4096 bytes after valid progress and compute
lines are hidden. `hidden_reports` counts them. Use `--full --json` for the raw
tail. When `truncated` is true and the
first error is missing, try `--tail-bytes 16384` and then `65536`. The last
error from a distributed launcher can hide the original exception.

## Active Jobs and History

`queue` returns only queued, leased, starting, running, and cancellation-pending
jobs. Entries are small summaries: `run_id`, `project`, `status`, GPU IDs,
resource requests and timestamps. Use `job RUN_ID --full --json` for commands
and environment settings, and `logs RUN_ID --json` for console output.

`history` returns succeeded, failed, and cancelled summaries across the selected hosts,
newest completion first. Each entry includes `server_id` and `run_id`. Defaults
need no flags: the first page contains up to 10 jobs. To filter a project, use
`history --project NAME --json`. To continue, pass the response's `next_cursor`
to `history --cursor CURSOR --json`, keeping the same project/server filters.
`--limit` optionally changes page size within 1–100. A null cursor ends paging.

If a host is unavailable, successful host data remains visible with
`outcome: partial`, `ok: false`, and exit code 1. History suppresses its next
cursor in that case to avoid skipping records; retry the same page after the
host recovers before concluding that the failed hosts have no jobs.

## Describe the Experiment Once

```json
{
  "api_version": "gpuops/v1",
  "id": "baseline-seed-42",
  "project": "example",
  "command": ["python", "train.py", "--seed", "42"],
  "working_directory": "/srv/experiments/example",
  "resources": {"host": "gpu-server", "gpu_count": 1, "memory_mib": 18000}
}
```

For the normal case, set `host` to an authorized, prepared server, omit `gpus`,
and set `gpu_count` to the needed number (or omit it for the default of 1).
GPUOps selects eligible GPUs when the job can run. Do not copy currently idle
GPU IDs into `gpus` just to make a submission. If the user explicitly requires
physical GPU IDs, use `gpus`; its length supplies `gpu_count`, and an explicit
count must match. Confirm only when the host or resource scale would exceed the
user's authorization, or a material unknown affects whether the experiment can
run as intended. Ordinary GPU selection needs no new confirmation.

Use `host: "auto"` only when GPUOps may choose the destination server too. On
the control machine, every registered candidate must be authorized for the
experiment and have the code, environment, data, and checkpoints ready. On an
installed server, `auto` considers only that server by default. The chosen destination is frozen at submission;
reconciliation does not move the job to another server.

Jobs use an idle GPU exclusively by default. To share one, set
`"exclusive": false` in `resources` and request a positive `memory_mib` per GPU
(for example, 11,500 MiB for each of two inference jobs). An exclusive request
specifies the free memory needed to start. A shared request reserves that memory
from lease until release, including model loading and cancellation in progress.
Use the expected per-card peak. The application can use more at runtime.
`expected_duration` is optional and supplies ETA evidence, not a time limit.
Commands are argument arrays; `working_directory` is an absolute remote path.
Set `runtime.conda_environment` or `runtime.environment` only when the experiment
needs them. Prepare the code, environment, datasets, and checkpoints on the
destination before submission; GPUOps runs the prepared command.

## Checkpoint storage

When the experiment saves checkpoints, identify its real output directory
and the size of a complete save, including optimizer state. Set
`resources.output_disk` when known. Budget the next save while the previous one
is still present. Check the submission sample and the live job explanation.
An accepted job waiting on disk should keep its run ID.

Use the [checkpoint guide](CHECKPOINTS.md) and
[copyable helper](../examples/checkpoint.example.py) in training code you
control. Coordinate retries across all ranks in a distributed job. If the
trainer only accepts paths, report that its writes still use the trainer's
own failure handling.

## Training progress at submission

Set `metadata.workload` to `training`, `evaluation`, `inference` or `other` by
primary purpose. Use `gpuops recap --since 30d --summary --json` for
[GPU hours](CLI_CONTRACT.md#workload-accounting). Check completeness and
label coverage. Read `totals.by_workload.training.card_hours` for the
deduplicated time of tagged training jobs, including failures. For trends
and the three costliest failures, use the Web recap or `--full`.

For [reported model FLOPs](CLI_CONTRACT.md#reported-model-flops), use
`gpuops recap --since all --project NAME --summary --json`. Quote
`totals.compute.flops` with coverage and incomplete or excluded counts.
A window assigns each run to its exit time. Running jobs appear separately.

Before submitting training, check the code and callbacks the job will actually
run. Reuse existing reports. When authorized to edit the training code, wire
missing emitters into the loop or a public trainer callback by default.
Keep the training configuration and numerical behavior unchanged.

- Emit [`GPUOPS_PROGRESS`](PROGRESS.md) with the [progress emitter](../examples/progress.example.py).
  Report the cumulative step and total across epochs, including the final step.
- When the model or framework provides a reliable count of useful forward and
  backward FLOPs, add [`GPUOPS_COMPUTE`](COMPUTE.md) with the
  [compute emitter](../examples/compute.example.py). Use the actual matrix
  precision. Count all ranks once and reset the count and clock on resume.
  Global rank 0 writes separate compute and progress lines to stdout.

After the first completed work, check `gpuops job RUN_ID --json` once. For
identical training entry points in a batch, start with a representative run.
Use the next routine inspection for submit-only requests. In `explanation.details`,
verify `progress` and, when expected, `compute.tflops_per_second`. Check
`compute.issue` before quoting `compute.mfu_percent`. An unknown hardware peak
can leave valid throughput without MFU. `eta_seconds` covers the reported phase.
Check `progress.eta_status` when no estimate appears. After a successful
run follow `explanation.next_action` and inspect the actual artifacts.
`read_result` indicates an updated output. `verify_result` needs closer review.

Compare a batch with `gpuops batch ID --metrics --json`. Each observed
`jobs[].metrics` can include job GPU hours, memory peaks, progress and
`compute.phases`. Compare like phases and precisions. Check
`possibly_incomplete`, sample gaps and report status. Use `--full` if phase
rows were omitted. For `not_saved` try `job RUN_ID --json` on the affected
run. A `none` result needs no retry. Routine checks can omit `--metrics`.

Missing permissions, counters or reports do not block an authorized submission.
State the limitation, keep missing metrics unknown and defer instrumentation
fixes to the next run. Never restart a running experiment to add reporting.

## Recover the Same Submission

For a comparison, give each manifest a short `metadata.purpose`, its
`variant`, a string `seed` if known, and its own `result_path`. Include a known
code version in `metadata.revision`. Job, batch and recap summaries expose
it as `code_revision`. GPUOps does not inspect the checkout. Only declare
paths the job actually produces. For a rerun, change the output destination
in the experiment itself and point the new manifest at that destination.
Reusing an absolute path across worktrees can overwrite an earlier result.
If reuse was intentional, check all writers with `recap --since WINDOW` and
verify the file's provenance before attributing it to any run. A reuse flag
only compares members of the current query. The [health and result checks](JOB_HEALTH.md)
separate process activity, a terminal exit code and file timestamps.

Use a batch for jobs that answer one comparison. Submit several manifests
at once for an automatic ID. For staged submissions on one controller, choose
a fresh name at the first submission and reuse it for new members. The files
can select different prepared hosts.

```sh
gpuops submit baseline.json --batch comparison-01 --json
gpuops submit candidate.json --batch comparison-01 --json
gpuops batch comparison-01 --json
```

The controller saves a plan before sending any job in a batch. Keep
`batch_id`, then read each file's `submission_state`. A later Agent can use
`gpuops batch list --project NAME --json` and `gpuops batch ID --json` to
see the plan and current outcomes. After an interruption use `gpuops batch
resume ID --json`. This keeps all prior identities. Repeating `submit`
creates more jobs, including with `--batch ID` which appends new variants.

Use `gpuops wait --batch ID --json` for a native wait or
`gpuops followup register --batch ID --json` for a handoff. Both snapshot membership at invocation.
Start the wait after the intended members are accepted. Check skipped input
indices. Later appends do not extend a running wait. When taking over a project,
use `gpuops recap --since 7d --project NAME --json` with a window covering
the last activity. This includes jobs with no follow-up. Review the actual results.
Optionally record a native analysis using `gpuops batch note ID --summary TEXT --json`.
Add `--needs-user` when a decision remains open.

A submission error includes `error_code`. `submission_state: not_accepted` means
the attempt was never sent or was rejected. A local journal creation error
requires repairing storage and retrying with `submit FILE --run-id ID --json`.
For `unknown`, preserve the run ID and use `gpuops reconcile RUN_ID --json`.
The saved request and frozen server are reused, whether that
destination is local or reached over SSH. If no output arrived,
`gpuops reconcile --list --json` lists unresolved local identities without SSH
or resubmission. A `journal_warning` accompanies accepted work whose local
bookkeeping needs repair; retain that ID as well.

Each `submit` without `--run-id` creates a new experiment, even for identical
input. To change a rejected manifest, make a corrected new submission. Do not
automatically retry permanent errors or replace an uncertain submission with a
new one. `reconcile` without a run ID explicitly retries **all** pending entries.

| Intent | Effect on experiments |
| --- | --- |
| `job`, `batch ID`, `watch`, `wait`, `recap`, `reconcile --list` | Read-only. Stopping a wait leaves the jobs running. |
| `reconcile RUN_ID`, `batch resume ID` | May submit the original request if absent, including unattempted valid batch members. |
| Fresh `submit`, including `submit --batch NAME` | Creates new run identities. |
| `cancel RUN_ID` | Requests termination. Only the first request time and optional reason are saved. Use a reason safe for follow-up receipts. |

## Interpret Job Explanations

Use `explanation.code` and `next_action` for current conditions. For past
queue delays, inspect `explanation.details.queue_wait` or the [observed
seconds by blocker](CLI_CONTRACT.md#queue-wait-observations) in `recap`.

| Code | Meaning and action |
| --- | --- |
| `not_before` | Wait until `details.available_at`. |
| `insufficient_output_space` | Inspect `details.output_disk` for the directory, available bytes and combined requirement. The job will wait without holding a GPU. |
| `output_disk_unavailable` | Check the output directory, mount and write permissions on the selected host. |
| `deadline` | The current schedule cannot meet the deadline; review the request. |
| `gpu_occupied` | An exclusive request needs an idle GPU free of managed jobs, or a shared request is blocked by an existing exclusive job. |
| `insufficient_free_memory` | The current per-card budget includes outstanding reservations. Follow `next_action` below. |
| `gpu_job_limit_reached` | Shared slots are full. Use `job RUN_ID --full --json` for the managed jobs holding those slots. |
| `worker_unavailable` | For `next_action: free_disk_space`, restore free space first and recheck. Otherwise inspect the Worker with `fleet status` before starting it. |
| `failed` | Inspect the recorded failure reason and managed logs before another run. |
| `unknown` | Evidence is incomplete, mixed, stale, or unsupported by the installed Worker. |

For GPU blockers, `next_action` considers the required number of eligible
cards. On `wait`, keep the requested peak. On `inspect_gpu_status`, check
`status --server ID --full --json` for missing samples or unexplained use.
On `adjust_resources`, too few candidate cards can fit the request even at
total capacity. Check `details.insufficient_total_memory_gpu_indices` and
review the workload or authorized hardware. Never lower the reservation
below the actual expected peak to bypass the queue.

Explanations describe evidence at `observed_at`. The scheduler confirms
availability twice before launch. Cancellation applies to GPUOps-managed jobs;
do not kill an unmanaged process or bypass the queue with direct SSH execution.

For installation and repair, see
[Remote Worker](https://github.com/OHHHHHHei/GPUOps/blob/main/docs/REMOTE_WORKER.md). For the acceptance procedure, see
[Roadmap](https://github.com/OHHHHHHei/GPUOps/blob/main/docs/ROADMAP.md). Published checks and limits are summarized in
[Release validation](https://github.com/OHHHHHHei/GPUOps/blob/main/docs/VALIDATION.md).

For a failed job, start with `explanation.details.failure` and
`explanation.next_action`. Use `logs` to verify the hint. A signal or a
nonzero exit alone cannot prove an out-of-memory error. For memory sizing,
check each card's `explanation.details.memory_peaks` samples and gaps.
A short spike or an untracked process may make the true peak higher.
Do not automatically lower the next request.

## Choose one way to wait for results

Submission alone leaves follow-up registration off. If the user asks only
for submission, return the run IDs. When analysis should continue here, pick
one owner for the jobs that inform the same decision.

- If this turn will wait, or a background task or native trigger will bring
  the results back to the same chat, skip GPUOps follow-up registration.
- Otherwise hand off once to GPUOps from a supported original desktop chat,
  save the group ID and check `armed`. True means a pending follow-up and
  a loaded checker. Delivery is confirmed separately by ACK. If false, check
  the event state and any `background_error`.
  If loading failed, run `gpuops followup enable --json` and verify
  `gpuops background status --json` shows a loaded checker for pending
  work. End the turn after a successful handoff. A brief startup check is
  fine. Avoid a second trigger or wait for completion.
- On resuming work, check the existing trigger and
  `gpuops followup list --run-id RUN_ID --json` first. Repeat `--run-id`
  for other jobs. Check the server, destination chat and `job_count`. To switch,
  retire the old trigger or use `gpuops followup stop GROUP_ID --json` for
  the pending group. A queued message may still arrive. Keep unrelated
  groups enabled.

### Wait in the Agent's task

For all active jobs, one `queue` already includes assigned GPUs. For a
specific group, `watch --until-change` survives transient disconnects.
Check every row even on exit 124. If you need another change after handling
the first, compare a plain `watch` snapshot with your last result before
starting again. A new invocation has no memory of earlier states. Use
`wait --fail-fast` when you must catch an existing failure as well.

Use one `gpuops wait RUN_ID ... --json` when this turn can wait or command
exit resumes the chat. Leave out `--timeout` unless the user explicitly
requests a time limit. A detached shell alone cannot wake a chat. A client
may still end its background command. When a job could outlast that limit,
prefer a durable native trigger or a supported Follow-up. The command groups
queries by server and handles temporary disconnects.

Keep the original member IDs and read `jobs[]` on every exit. Until all jobs
finish, compact output skips routine context and healthy result paths. Read
`job` for one member or add `--full` when those details matter.

- Exit 124 ends the wait. Continue for the original set, or wait for just
  `pending_run_ids` and refresh the whole set before reporting.
- Use `--fail-fast` when failure or cancellation warrants an early decision.
  On `job_unsuccessful`, inspect the affected runs. If the rest should continue,
  wait for the original set **without** `--fail-fast`. Including a known
  failure with that flag will return immediately on the next check.
- To catch another failure early, use `--fail-fast` only on the remaining IDs.
  Finally wait on the original IDs without the flag. Once all are terminal,
  this returns after one query round. For one failure and five successes,
  expect six rows, `all_terminal: true` and exit 1 even if the last five
  returned exit 0. If the batch has grown, use the saved IDs for this check.

### Hand off to GPUOps

Capture the exit code and complete JSON of `register`, `acknowledge` and
`complete` before processing their output. A successful formatter can mask
a rejected registration. If the host prevents the command from starting,
resolve that first. When submission may have reached the server, reconcile
the original ID before considering another submission.

If the ACK output was lost, `gpuops followup show EVENT_ID --receipt-only
--json` checks delivery without taking ownership. A duplicate ACK cannot
recover the first receipt. Follow the [recovery steps](FOLLOWUPS.md#check-a-missing-receipt)
before resuming interrupted work. Use the group ID to check pending events.

Register once with `gpuops followup register --batch ID --json` or
`gpuops followup register --run-id A --run-id B --json`. Use one `--run-id`
per job. An optional `--action TEXT` can specify the agreed deliverable.
Keep any existing trigger when it already owns the wait.

For richer requests use `gpuops followup register FILE --json` from Orca, Codex Desktop, Claude Code
Desktop or Antigravity. Omit `target` for automatic session discovery. One run also
uses a group. In the `gpuops.followup/v1` document, include the following.

- `jobs` lists the submitted `run_id`s and their `server_id`s; they may span
  servers.
- The default `mode` is `all_terminal` for one message per comparison.
  Choose `per_job` only when each result warrants its own message and action.
  Success, failure, and cancellation all count as finished.
- Keep the requested comparison, deliverable and limits in a short `action`.
  Use `context` for optional background or paths. GPUOps supplies the job
  references and receipt commands.
- `notify` stays `none` unless the user asked for email; `terminal` mails when
  the jobs finish and `analysis_complete` mails after the analysis is recorded.

In an Orca structured chat, confirm `harness: orca-chat` on the registration.
The Mac needs the [Orca delivery adapter](FOLLOWUPS.md#orca-chats). If the
handoff fails, inspect `gpuops followup capabilities --json` for `origin_error`
and report the problem. Keep the same jobs. Do not bind the inner agent ID.

When the completion message arrives, run `gpuops followup acknowledge EVENT_ID
--json` first and continue only when `ok` and `first_receipt` are true. Use
`details_command` for context or to recover omitted outcomes before analysis.
Reuse earlier findings. Otherwise refresh the evidence with `batch` or `job`,
perform the returned action in the given workspace and report in this chat.
Record the result with
`gpuops followup complete EVENT_ID --summary TEXT --json`. The original Orca
chat supplies its own identity. For other external adapters pass `--session`
to both commands. See [follow-ups](FOLLOWUPS.md) for supported
client versions and the adapter protocol.

## Account and Ownership Scope

One Worker and its queue coordinate jobs under one trusted Unix account on a
server. An external compute process blocks exclusive work. A shared job can run
alongside it when the remaining budget covers the request. External processes
count at observed usage and occupy no GPUOps slot. GPUOps-managed shared jobs
reserve at least their requested memory even while loading. Cancellation controls
only verified GPUOps-managed processes.

The Web console can hold memory for up to 30 minutes per card. In
`gpuops status --json`, `hold.status: holding` identifies a hold shared
by all chats using this Worker account. Check each card's
`hold.available_after_release_mib` and, for exclusive work,
`hold.exclusive_after_release`. Missing fields mean the handoff is unverified.
Do not add the requested hold size to the current free memory.

For two held cards, submit the authorized job with `gpu_count: 2` and its
full per-card memory requirement. The Worker releases only the assigned
helpers before launch. A one-card job from another chat may take one first.
Use a fixed host if only one server is prepared. Direct launches bypass
the handoff and require manual release.
