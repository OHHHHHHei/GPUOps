---
name: gpu-infra
description: Inspect GPU resources and manage queued experiments on registered Linux NVIDIA servers through GPUOps. Use for GPU status, process ownership, submission, queues, managed logs, checkpoint disk protection, training progress, TFLOP/s and MFU reporting, recovery, cancellation, or returning to the original chat when experiments finish.
---

# GPU Infra

Use `gpuops` with `--json` from any experiment directory. On a compute server
use the Worker's Unix account and `~/.local/bin/gpuops` if needed. From
source use `uv run gpuops`. Consult the [Agent guide](docs/AGENT_GUIDE.md)
or [CLI contract](docs/CLI_CONTRACT.md) as needed.

Check `gpuops version --json`. On `version_mismatch` update the older end.
Only deploy from an updated controller within an authorized upgrade.
Resume interrupted waits with the same IDs once versions match.

## Discover and Inspect

`server list --json` reads the registry. `server add SSH_ALIAS --json`
can install, upgrade or start a Worker. Queries and automatic placement
default to the registered fleet on a controller and the local server on
a compute host. `job`, `logs` and `cancel` use the saved destination when
available. Verify the target before overriding it with `--server ID`.

Start with the small JSON view. On `gpuops.cli/v2`:

- `status --json` returns a server array with GPU capacity and `worker.ready`.
  Use `status --server ID
  --full --json` for process ownership. Use `doctor` or `fleet status` for diagnostics.
- `queue --json` lists active jobs in `servers[].jobs`. `history --json` returns ten terminal jobs.
  Continue with `--cursor` from `next_cursor`. For `recap`, `batch list` and
  `followup list`, continue with `--offset` from `next_offset`. Keep filters.
  Check partial results and offline hosts before concluding a job is missing.
- `job RUN_ID --json` shows status, blockers and next action. Check
  `explanation.details.progress` for the last step and `eta_status`, and
  `queue_wait` for past delays. On failure, check `failure` and `next_action`.
  Per-card `memory_peaks` are observed lower bounds. Check samples and gaps.
  A null peak means missing evidence. Never reduce a request from this alone.
  Use `--full` for commands or environment. Queued jobs may have no log.
  For results, follow `read_result` or `verify_result` and inspect the artifact.
  `logs RUN_ID --json` hides valid reports before taking 4 KiB. Add `--full`
  for raw lines. If truncated and the original error is missing, increase
  `--tail-bytes` to 16384, then 65536. Later ranks may only show secondary
  errors. For `console_incomplete`, check artifacts for missing evidence.

## Submit Within the Authorized Scope

Prepare the experiment's code, environment, data, and checkpoints on the chosen
server before submitting. Use a `gpuops/v1` manifest with an argv command and an
absolute remote `working_directory`. See `schema job --json` for fields. On
rejection use `validation_errors[].loc` and any `allowed` choices.

For checkpoints, use [both disk protections](docs/CHECKPOINTS.md).
When the directory and size are known, set `resources.output_disk.directory`
to the remote directory and `min_free_mib` to a full additional save plus
headroom. A job with low or unavailable `output_disk_at_submission` can
be accepted. Inspect `job` before acting. Never guess paths or delete
checkpoints to make room.

For single-file saves, copy [the helper](examples/checkpoint.example.py)
as `checkpoint_saving.py` and wrap the training code's save call. Coordinate
distributed retries across ranks. A manifest alone cannot protect the write.

**Before submitting training**, check the training loop or trainer callbacks
for both reports. Reuse existing emitters. Where code changes are authorized,
add missing reports by default. Only global rank 0 writes them to stdout.

- [`GPUOPS_PROGRESS`](docs/PROGRESS.md) — use [ProgressEmitter](examples/progress.example.py)
  at the start, every 10–30 seconds and at the end. Count steps across epochs.
  Use `None` for an unknown total.
- [`GPUOPS_COMPUTE`](docs/COMPUTE.md) — when useful model FLOPs can be counted
  reliably, use [ComputeEmitter](examples/compute.example.py) alongside progress.
  Count all ranks once. Assign each operation to one phase and precision.
  Reset FLOPs and elapsed time on resume. Never infer FLOPs or MFU from GPU utilization.

**After launch**, check `gpuops job RUN_ID --json` once after the first work
interval. For a batch, sample one run per training entry point.
In `explanation.details`, verify `progress` and, when expected,
`compute.tflops_per_second`. Check `compute.issue` before quoting `compute.mfu_percent`.
For submit-only requests, defer verification to the next routine inspection.
Explain any missing metrics. Keep authorized training moving and apply fixes
on the next run without restarting a live job for reporting.

Start only requested experiments. Set the prepared, authorized
`resources.host` and `gpu_count` (default one). Allow automatic allocation
within this scope without asking for card IDs. Set `resources.gpus` only
for explicit physical GPU choices. Use `host: "auto"` only when every
candidate is prepared and authorized. Ask only for missing requirements
or to exceed authorized resources.

In `gpuops status --json`, `hold.status: holding` belongs to this Worker
account. Check `hold.available_after_release_mib` per card and, for exclusive
jobs, `hold.exclusive_after_release`. Missing fields mean unverified capacity.
Submit the full request normally without manual release or killing helpers.
At equal queue demand, `auto` prefers verified holds that fit the whole job.
Any chat on this account can use them. A hold grants no permission to start work.

Jobs are exclusive by default. For sharing set `exclusive: false` with a
positive per-card peak `memory_mib`, reserved from lease until release.
Insufficient capacity keeps the job queued.

For memory blockers follow `job`'s `next_action`. On `wait` keep the
requested peak. On `inspect_gpu_status` check telemetry. On `adjust_resources`
review candidate hardware. Never understate memory to get scheduled.

Set `metadata.workload` by primary purpose (`training`, `evaluation`, `inference`
or `other`). For GPU hours use `recap --since 30d --summary --json`.
Check `partial` and `labeled_percent` before quoting training hours.
`card_hours` deduplicates overlapping allocations. Do not add category totals.
For cumulative model FLOPs use `recap --since all --project NAME --summary --json`.
Quote `totals.compute.flops` with `coverage_percent` and incomplete or excluded
job counts. Whole runs count at exit, including failures. Missing means unknown.

Describe the comparison with string metadata `purpose`, `variant`, `seed`
and `result_path`. When known, put the code version in `metadata.revision`
(shown as `code_revision`). Give each run, including reruns, its own
output path in both the actual program and metadata. Changing workspaces
does not separate writes to the same absolute path.

- Use `submit job.json --json` for one run, or `submit baseline.json
  candidate.json --json` for an automatic batch.
- For staged comparisons choose a fresh name at the **first** submission.
  Run `submit baseline.json --batch NAME --json` then `submit candidate.json
  --batch NAME --json` on the same controller, even across servers.
- Keep `batch_id` and all accepted IDs. Check every `submissions[]` entry
  even on exit 1. After interruption, use `batch list --json`, inspect
  `batch ID --json` and recover with `batch resume ID --json`.
  Repeating `submit` adds runs even with the same batch name.
- For comparisons use `batch ID --metrics --json` once. Check `jobs[].metrics`
  for job GPU hours, peaks, progress and `compute.phases`. Compare matching
  phases and precisions. Flag `possibly_incomplete`. For `omitted_phases`,
  use `--full`. For `report_status: not_saved`, try `job` on that run.
  `none` needs no retry. Missing evidence never counts as zero.

`recap --since 7d --project NAME --json` includes jobs without follow-ups.
Adjust the window to cover the last activity. Investigate [possible
stalls](docs/JOB_HEALTH.md). Read actual outputs before drawing conclusions.
In batch and wait responses, check top-level `purpose`, `batch_id` and
`remote_workspace` for common values. Prefer `observation.result.path`
over `result_path`. Optionally use `batch note ID --summary TEXT --json`
after analysis. Mark open decisions with `--needs-user` on notes or
`followup complete`.

Validation and readiness checks are automatic. With one destination, a
ready Worker can queue jobs while GPU telemetry recovers.

## Choose who waits for completion

Choose one owner per comparison. For submission alone, skip both.
Use `queue --json` for all active jobs. For selected states and GPU indices,
including finished jobs, use `watch RUN_ID ... --json` or `watch --batch ID --json`.
Add `--until-change` for the next transition. It retries disconnects, but
each invocation starts fresh. Before repeating it, compare a snapshot with
the last result. Use `wait --fail-fast` if failures matter. Inspect
`jobs[].status`, `previous_status` and `observation_error` even on exit 124.
Exit 0 means a successful read. Avoid loops of short waits or log queries.

- **Agent waits.** Use an existing trigger alone, or run one
  `wait --batch ID --json` or `wait RUN_ID ... --json` for the entire group
  when the turn stays active or command exit resumes the chat. Wait until
  completion. Add `--timeout` only for an explicitly requested time limit.
- **GPUOps waits.** If no native mechanism will resume the chat, register
  once from the original supported chat. Save the group ID. End the turn
  when `armed` is true. If false, check the existing event status. For
  `background_error`, retry the same registration to load the checker.

For runs likely to outlast the client, prefer a durable native trigger or
one supported Follow-up.

Read `jobs[]` and `skipped_indices` even on error. Before all jobs finish,
`wait` omits routine metadata and result paths. Use `job` for one member
or `--full` for all details. Exit 124 ends only the wait. Continue with
the original set. Use `--fail-fast` only when
an early failure changes the next step. After `job_unsuccessful`, inspect it
and wait for the original set **without** `--fail-fast`. To catch another
failure early, wait on `pending_run_ids` only, then check the original set
without the flag. A successful subset never clears an earlier failure.
If the batch grew, use the original IDs for that final check.

On takeover check native triggers and `followup list --run-id RUN_ID --json`
(repeat `--run-id`). Verify chat, server and group size. Retire the old
trigger or `followup stop GROUP_ID --json` before switching. Leave unrelated
groups alone. Queued messages cannot be recalled.

### When GPUOps waits

After all intended submissions are accepted, use `followup register --batch ID
--json` or `followup register --run-id A --run-id B --json`. Use one flag
for a single run. Add `--action TEXT` for specific instructions. The checker
on macOS sends one group event. Delivery still needs the original chat.

For custom options use `followup register FILE --json` (or `-` for stdin).
Omit `target` in the original supported chat. See the
[`gpuops.followup/v1` example](examples/followup.example.json).

- Use `batch_id` for the currently accepted batch or list each `run_id`
  and its `server_id` in `jobs`. Later additions need separate handling.
- Prefer `mode: "all_terminal"` for one message covering the whole comparison.
  Use `per_job` only when each result needs independent action or the user
  requests individual messages.
- State the agreed task and limits briefly in `action`.
  Put optional background in `context` as a flat
  object of string keys and string values.
- Set `notify` to `none` unless the user requested email. Choose
  `analysis_complete` for one email after recording the analysis.

In an Orca structured chat, check that registration returns `harness: orca-chat`.
GPUOps uses the outer chat ID and the configured `orca-chat` adapter. If
unbound, check `followup capabilities --json` for `origin_error`. Report the
failed handoff and keep the original jobs. Never substitute an inner thread ID.

Run the completion message's ACK first. Read the exit status and full JSON
before filtering. A pipe to `head` can hide a failure or truncate a receipt.
Start work only when `ok` and `first_receipt` are true. If the reply was lost,
use `followup show EVENT_ID --receipt-only --json`. This grants no ownership.

- For `sending`, `queued` or `delivery_unknown`, retry the ACK in the original chat.
- `received`: resume only if this turn can confirm it claimed that event and
  no one else is handling it. Recover the action with ordinary `show`.
  Otherwise stop.
- `completed`: read the summary with ordinary `show` and reuse it.

Use `details_command` for saved context or `omitted_outcomes`. Refresh results
with `batch` or `job`, follow the agreed `action` in `workspace` and report here.
Record findings with `followup complete EVENT_ID --summary TEXT --json`.
See [follow-ups](docs/FOLLOWUPS.md) for recovery and delivery details.

## Recover and Cancel

- `accepted` is durable. Retain the Run ID even on `journal_warning`.
- `not_accepted` means unsent or rejected. For local journal write failure,
  fix storage and retry `submit FILE --run-id ID --json`.
- For `unknown` use `reconcile RUN_ID --json` on the submitting machine.
  It may submit the saved request to its original destination. Use
  `reconcile --list --json` to find pending IDs locally. Bare `reconcile`
  retries **all** pending entries. Journals are local to each machine.

If the shell blocked launch, fix access before retrying. Never replace an
uncertain submission with a fresh one or automatically retry permanent errors.

Use `cancel RUN_ID --reason TEXT --json` for authorized cancellations. Keep
the reason brief and safe to share in follow-up receipts. The first
request is retained. Confirm the terminal state. Never edit queue files,
adopt unmanaged processes, or kill a process merely because it appears
in `status`. Inspect Worker, queue, job and logs when scheduling fails.
Bypass the queue only with explicit authorization.

One trusted Unix account shares the Worker queue. External compute processes
block exclusive jobs. Shared jobs may run alongside them when the remaining
memory budget permits. Accepted work continues while the control machine is offline.
Workers need an explicit `fleet start` after a server reboot.

## Web and ETA

The loopback Web console (`gpuops web`) shows estimates from progress logs or
an optional `schedule.expected_duration`, labelled with their source. GPU
utilization and process age alone cannot predict a release time.
