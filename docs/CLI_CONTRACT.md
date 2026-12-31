# Agent CLI contract

GPUOps accepts prepared commands and manages their GPU execution lifecycle. Any
Agent with terminal access can use this interface. The optional Codex skill is
guidance, not a runtime dependency. Commands execute with the SSH account's
permissions; GPUOps does not sandbox untrusted code.

## Versions and compatibility

Run `gpuops version --json` to inspect the installed release and interface names.
GPUOps requires the same published release on the controller, server CLI,
and running Worker. RPC requests carry `release`; a mismatch is rejected with
`version_mismatch` without retrying an older interface. The 0.7.9 server also
accepts `watch` from 0.7.3 through 0.7.8 to preserve in-flight waits. Only
0.7.8 and 0.7.9 clients can request metrics. This exception is limited
to the unchanged read-only request. A rejected submission is
not accepted. Check which side is older. Update an older client first.
For an authorized server upgrade, run `gpuops deploy install --server ID --json`
from the updated controller. An older client could reinstall an older server release.

Deployment, Worker stopping, and read-only diagnostics remain available to repair
an installation. `server list` only reads the local registry; deployment and Worker
status report the installed and running versions. The compact terminal
interface is `gpuops.cli/v2`. Job manifests and Worker RPCs retain `gpuops/v1` and `gpuops.worker.rpc/v1`.

JSON shapes remain command-specific. Unknown manifest fields are rejected.
Version 0.4.0 removed `queue --all` and hidden `--host` arguments. Use `queue`
for active summaries, `history` for completed tasks, and `job` for execution details.
Use `--server ID` for registered targets, including a submission override;
`deploy --ssh-alias ALIAS` addresses an unregistered SSH host for maintenance.
Web binding uses `--bind`.

For `job`, `logs` and `cancel` an explicit `--server` takes precedence.
Otherwise the saved submission routes directly to its configured server.
GPUOps reports `destination_changed` if the server or SSH target changed.
It does not search for a copy on another host after a connection failure.
With no submission record the controller searches the configured fleet.
For `ambiguous_job` select a matching server explicitly. A search without
a match reports `job_not_found` only if all servers answered. Otherwise
check `job_lookup_incomplete` or `version_mismatch` before taking action.
A pending local entry permits inspection. An implicit cancellation returns
`submission_unconfirmed` until acceptance is known. Verify the job before
using `cancel --server` in this situation.

## Output and exit status

With `--json`, stdout contains one JSON document on one line. Human formatting
without `--json` is outside the automation contract.

### Compact output

CLI v2 defaults to decision-relevant summaries. For callers that need the
former detail level, check `cli_api_version` and add `--full` on supported
commands. This changes presentation only. Stored records, Web data, the
external delivery envelope and Worker protocols retain their fields.

- `status` shows process counts. Use `status --server ID --full` for process
  owners, command lines, device IDs, raw timing and power data. `fleet` keeps
  Worker readiness, errors, version and heartbeat diagnostics.
- `validate` shows identity and resource requests. `submit`, `reconcile` and
  `cancel` return short receipts. `job` keeps identity, workspace, resources,
  timing, observed outcomes, explanation code, next action and any blocker
  message. `job RUN_ID --full` also returns the command, environment, arbitrary
  metadata, internal launch and lease fields. Keep those details private.
- `history` returns 10 jobs by default (50 with `--full`). An explicit
  `--limit` takes precedence. Pass `next_cursor` to `--cursor` with the same
  filters. Check offline servers even when the cursor is null.
- `recap`, `batch list` and unfiltered `followup list` support `--limit N`
  (default 10) and `--offset N` (default 0). Pass a non-null `next_offset`
  to the next call with the same filters. Offsets address the current list,
  which may change between calls. Use `--full` instead of paging to export
  all details. Long note previews carry `note_truncated` or `summary_truncated`.
- `logs RUN_ID --json` hides valid progress and compute records for this
  run before returning up to 4096 bytes. The Worker scans the last 64 KiB
  or the requested size, whichever is larger (at most 1 MiB).
  `hidden_reports` counts removed records in the scan. Malformed lines stay
  visible. `truncated` means the scan or returned tail omitted earlier bytes.
  Text and `--full --json` return unfiltered output, defaulting to 65536 bytes.
  Set `--tail-bytes` to change the return limit in either mode.
- `schema job --json` returns the local manifest schema under `schema`.
  For invalid manifests, use `validation_errors[].loc`, `type`, `msg` and,
  when supplied, `allowed`. Unknown fields are reported at their parent
  with the supported field names. Custom map keys and input values stay private.
  Use positive seconds or strings such as `4h` for `schedule.expected_duration`.
  A valid manifest without a workload label gets the nonblocking
  `warnings: ["workload_unset"]` in `validate --json`.

### Exit codes

- Exit **0** means the requested operation succeeded. `job` can return 0 for a
  successfully queried job whose status is `failed`; inspect the job itself.
- Exit **1** means an operation failed, or a fleet query returned partial results.
  Parse the available JSON before deciding what to do next.
- Exit **124** means `wait` or `watch` reached its time limit. Check the
  returned rows. `wait` also includes `pending_run_ids`.
- Exit **2** indicates command-line parsing/selection errors. Some validation
  failures detected during execution use exit 1; `error_code`, not the numeric
  exit status alone, classifies the failure.
- `status` and `doctor` retain their monitoring exit semantics. A successful GPU
  observation does not establish scheduling readiness; read `worker.ready` in
  `status`, or let `submit` perform the readiness check.

The normal error object contains `ok: false`, `error_code`, and a human-readable
`error`. Submission errors additionally expose `submission_state` and, once
assigned, `run_id` and `server_id`. Do not parse the English error message as a
machine-readable category. Known codes include `invalid_argument`,
`invalid_manifest`, `host_unavailable`, `worker_unavailable`, `run_id_conflict`,
`job_not_found`, `storage_quota_exceeded`, `unsupported_option`, and `io_error`.
Other codes remain possible; automatic retry is not implied by an unfamiliar
code.

When no target is configured, `status`, `doctor`, `queue`, `history`, `fleet`,
`job`, `logs`, `cancel`, `notify`, `deploy`, and new automatic submissions exit 1
with `no_servers_registered`. A server-local installation still supplies its
own default target for client commands. Deployment accepts a direct
`--ssh-alias`. An empty `server list` succeeds, and submission recovery can
use the destination saved in the journal.

For `worker run` and `worker start`, a zero or negative `--interval` is rejected
before starting a Worker. With `--json`, stdout contains
`{"ok": false, "error_code": "invalid_argument", "error": "--interval must be positive"}`,
stderr is empty, and the exit status is 2. Without `--json`, the same error is
printed as human-readable text on stderr.

## Core operations

| Command with `--json` | Stable result fields / shape | Interpretation |
| --- | --- | --- |
| `version` | Version object above | Local discovery; no network calls. |
| `server list` | `ok`, `servers[]` with `id`, `label`, `ssh_host` | Local controller registry. |
| `server add SSH_ALIAS` | `ok`, `server`, `installed`, `ready` | Registers only after Worker readiness; `installed: false` means a deployment was reused. |
| `submit JOB_FILE` | `ok`, `run_id`, `server_id`, `submission_state`, `durable`, `reconciled`, `job` | Keep the Run ID. Acceptance means durably queued, not necessarily running. |
| `submit FILE FILE ...` | `ok`, `batch_id`, `outcome`, `submissions[]` | Ordered per-file receipts or errors. Check every entry. |
| `batch list [--project NAME]` | `batches[]`, `invalid_records[]` | Find plans on this controller, newest changes first. |
| `batch ID` | `jobs[]`, `incomplete_indices`, `unavailable_indices`, `resume_command` | Inspect saved membership and current remote state. |
| `batch resume ID` | `batch_id`, `submissions[]` | Reconcile unresolved receipts and submit unattempted jobs. |
| `batch note ID --summary TEXT [--needs-user]` | `batch_id`, `note_at`, `needs_user` | Replace the local conclusion and decision flag. |
| `wait --batch ID` | `batch_id`, `jobs[]`, `skipped_indices`, `pending_run_ids` | Wait for the accepted members. |
| `recap [--since DURATION_OR_ALL] [--project NAME] [--server ID] [--summary]` | `from`, `to`, `totals`, `projects[]`, `partial`, `errors` | Recent activity, exceptions, conclusions, GPU hours and reported model FLOPs. |
| `wait RUN_ID ...` | `ok`, `all_terminal`, `pending_run_ids`, `jobs[]` | Wait in this process for the requested jobs. |
| `watch RUN_ID ...` or `watch --batch ID` | `ok`, `all_terminal`, `jobs[]` | Read selected states and allocations. Add `--until-change` for the next status change. |
| `queue` | `ok`, `outcome`, `view: "active"`, `servers[]` with `server_id`, `online`, `jobs` | Active summaries only; a failed server carries its error rather than proving an empty queue. |
| `history` | `ok`, `outcome`, `jobs`, `servers`, `next_cursor` | Recent terminal summaries. Continue using the same filters. |
| `job RUN_ID` | `ok`, `server_id`, `job`, `explanation` | Current state, observed execution result and next action. |
| `logs RUN_ID` | `ok`, `server_id`, `content` and log metadata | Bounded retained output; not a promise of the entire original log. |
| `cancel RUN_ID` | `ok`, `server_id`, `durable`, `job` | A durable cancellation request. Query until terminal. |
| `reconcile RUN_ID` | Same accepted result as submit, or a submission error | Reuses the saved request and original destination. |
| `reconcile --list` | `ok`, `pending` | Local unresolved submissions; no network calls. |
| `status` | Array of server observations, each with `server`, `online`, `data`, `worker` | `worker.ready` is independent of GPU collection. |

Fleet operations use `outcome: "success"`, `"partial"`, or `"failed"`.
Partial results have `ok: false` and exit 1 while retaining successful hosts.
History suppresses `next_cursor` on partial results to avoid skipping records.
Raw GPU telemetry and human messages may gain device-specific fields;
Agents should use documented state/readiness and job fields for decisions.

On macOS, `alerts status --json` reports the alert switch (`enabled`), the
last completed check (`checked_at`, nullable), and the last
observations (`servers`). Each observation has a `server_id` and a `status`:
`ready`, `stopped`, `not_ready`, or `unknown` when the status query failed.
Check `checked_at` before treating the observations as current. This command
reads local state only; use `fleet status` for a fresh query.

`alerts enable --email-config CONFIG_FILE` adds local Worker stop/recovery email
using the same SMTP file format as `notify configure`. `alerts enable --no-email`
removes local email settings while keeping desktop alerts. These options are
mutually exclusive and valid only with `enable` (other actions exit 2 with
`invalid_argument`). Plain `enable` preserves saved settings; `disable` stops
both channels and retains email settings.

Alert results include `email_configured`, `email_recipient` (nullable), and
`email_error` (nullable, for configuration errors or test delivery failure).
Server observations include `disk_free_bytes` for the Worker state filesystem,
or null when unavailable. Below 512 MiB, the Mac warns once per channel until
a new measurement shows at least 1 GiB free. The `disk_notified` and
`email_disk_notified` flags track these warnings independently of Worker status.

For jobs using `resources.output_disk`, `output_disks` maps running job IDs to
measurements. A null value means no current sample. An empty map clears prior
job alerts. The Mac tracks consecutive low readings per job in
`output_low_samples`. The `output_notified` and `email_output_notified` maps
track the last reported reason per job and channel. See [notifications](NOTIFICATIONS.md).

Server observations retain `stop_notified` for desktop delivery and add
`email_stop_notified`, plus optional `notification_error` and `email_error` for
the latest delivery attempt. Delivery is independently deduplicated per channel.
`alerts test --json` attempts both configured channels and returns `ok`,
`notification_submitted`, optional `notification_error`, and `email_accepted`
when email is configured. It exits 1 on a channel or email configuration failure.
SMTP acceptance does not prove inbox delivery. Credentials are omitted.

`notify configure CONFIG_FILE`, `notify status`, `notify test`, and `notify disable`
manage optional server-side completion email. With `--json`, they return `ok`,
`outcome`, and `servers[]`, with `server_id`, `online`, `ok`, and either `result`
or `error_code`/`error` per server. They use the same target defaults as other
fleet commands. `configure -` reads SMTP settings from stdin.

Notification status includes `configured`, `enabled`, `enabled_since`, public
SMTP settings, `cursor`, `retrying_run_id`, `last_error`, `next_attempt_at`,
`last_sent_at`, `sent_count`, `config_error`, and `state_error`. It reads saved
configuration and delivery state; it does not prove the Worker is running.
Credentials are omitted. A test result of `accepted: true` means SMTP accepted
the message, not that it reached an inbox. See [notification setup](NOTIFICATIONS.md).
Email is independent of job submission and never changes the job's result or
Worker readiness.

`submit JOB_FILE --email default|off` overrides `metadata["gpuops.email"]`.
`off` suppresses this job's server-side completion mail without affecting follow-up
mail. `default` removes the override and uses the Worker's configured policy.
All eligible Workers must run the controller's release; no capability probe or
per-host downgrade is performed.

## Observe selected jobs

Use `gpuops queue --json` for all active jobs. Use
`gpuops watch RUN_ID ... [--server ID] --json` for a snapshot of selected
jobs, including finished members.
`gpuops watch --batch ID --json` selects the accepted members when invoked
and includes `batch_id` and `skipped_indices`. Both forms use the same saved
destinations, ordering, deduplication and per-server reads as `wait`.

`--until-change` uses each job's first successful read as its baseline.
It returns immediately if all members are terminal. Otherwise it checks
unfinished jobs every 30 seconds until a status changes.
Only changed rows include `previous_status`. A previously finished sibling
will not trigger another return. Transitions before the first read or between
samples can be missed. Each invocation starts fresh. Before waiting again,
compare a snapshot with the previous response to catch changes during
analysis. There is still a gap before the new baseline. Progress and log
updates alone do not cause a return. Use `wait` for final outcomes and
`wait --fail-fast` for the first failure.

Each row includes `server_id`, `run_id`, `status` (null if unknown) and
`allocated_gpus` when recorded. Terminal rows include `exit_code`, possibly
null. The compact view keeps failures and observation warnings. Use `--full`
for the outcome fields available to `wait`, or `job` for detailed diagnostics.
Exit 0 means the query succeeded, even if a job failed. A snapshot reports
connection errors immediately. While waiting for a change, transport errors
are retried every 30 seconds with the existing baseline, indefinitely unless
bounded by `--timeout SECONDS`. If another host reports a change in the
same round, return that change and the connection error together. Partial
reads and permanent errors exit 1. An expired deadline exits 124 and can
still include rows with `previous_status`. Inspect all returned rows even
on error. Treat `observation_error` as stale or unknown. Neither mode
registers a follow-up.

## Wait for jobs in the current process

`gpuops wait RUN_ID ... [--server ID] [--timeout SECONDS] [--fail-fast] --json`
observes accepted jobs without registering a follow-up, sending messages or
changing jobs. Exiting this process ends the wait. The host client decides
whether a background command can resume the original conversation.

Run IDs retain their first input position. The local journal supplies the
original destination for each ID, so one invocation can span servers.
Use `--server` for jobs without a local journal entry. It must agree with any
saved destination. The initial query is immediate. Subsequent rounds wait
30 seconds and query unfinished jobs, up to 500 per request per server.
After all jobs finish, one final check refreshes declared results of earlier
finishers within the remaining timeout. A failed refresh reports `unavailable`
and preserves `previous_status` without changing a known job exit. Compare
only independently attributable outputs. `result_path_reused` flags paths
shared by multiple jobs on one server within the current view.
Each request has a 10-second timeout. Set `--timeout` to a positive integer
in seconds to bound the entire wait, including retries. SSH connection and
authentication errors can both return exit 255. Without `--timeout` the
command keeps retrying these errors indefinitely. Stopping the wait with
SIGINT or SIGTERM also stops the current query and leaves training alone.

Read every `jobs[]` entry, including on a nonzero exit. Each has `run_id`,
`server_id` and last observed `status` (null if unknown). Terminal entries
include `exit_code`, null when unavailable. Look for `failure_reason` and
`console_incomplete: true` when present.

When `all_terminal` is false, the compact `wait` response omits routine
metadata, active health and pending or updated result paths. It keeps
failure and cancellation details, health warnings, result problems, reused
paths, observation errors and the original `pending_run_ids`. Use `job`
for one member or `wait --full` for all observed details. The normal result
view returns once all jobs are terminal.

In completed waits, batch inspections and
Follow-up summaries, common `remote_workspace`, `purpose` and `batch_id`
appear once on the parent. Otherwise read each row. Prefer
`observation.result.path` and fall back to `result_path`. The compact view
uses `health_history_count` for earlier warnings. See `job` for their details.
`observation_error` means the last query failed. A previous status can be stale.

- All jobs succeeded. Exit 0 with `ok: true`.
- A job failed or was cancelled. Exit 1 with `job_unsuccessful` after the
  batch ends, or after the first round containing such an outcome with
  `--fail-fast`.
- The time limit expired. Exit 124 with `wait_timeout`. Keep the outcomes
  already returned. If a host was still being queried, its unanswered rows
  carry `observation_error` alongside the last status, if any.
  Continue with the original set, or just the remaining
  `pending_run_ids` if you will refresh the original set before reporting.
- A permanent lookup error such as `job_not_found`, `remote_command_failed`
  or an RPC `version_mismatch` ends the wait with exit 1. A compatible
  endpoint can return job states even while the Worker itself is upgrading.

`--fail-fast` checks every requested job, including failures reported by a
prior invocation. After an early failure, wait on the original IDs without
that flag for a complete result. To watch for further failures early, apply
the flag only to pending IDs. A later successful subset says nothing about
the earlier failures. Check the original IDs together before reporting.
Omit `--timeout` unless an explicit deadline applies. A native
task may wake its Agent on every command exit, including 124. After a
version mismatch, resume the original wait once versions match without
submitting the experiments again.

If the current chat can be identified and has active follow-ups for these
jobs, the CLI warns on stderr and includes `existing_followup_ids` in the
result. It leaves the registrations alone.

## Experimental completion groups and session follow-ups

Choose one way to resume analysis. If an Agent is already staying for the
result or has scheduled a native trigger for this chat, skip registration.
Otherwise register one group per comparison and let the checker wait.
Submitting a job does not register a follow-up.

`followup list --run-id ID --json` reports matching local groups and events.
Repeat `--run-id` for a batch. See the [lookup fields](FOLLOWUPS.md#check-whether-jobs-already-have-a-follow-up)
before changing a registration that covers several jobs.

Use `followup register --batch ID [--action TEXT] --json` or
`followup register --run-id ID [--run-id ID ...] [--server ID] [--action TEXT] --json`
for one group notification. The command returns after registration. It
automatically selects the current supported chat and snapshots the accepted
members. A short retry in the same chat and workspace preserves an existing
group's custom action when no new action is supplied. A conflicting action
is rejected. Check `existing_followup_ids` for overlapping groups in the chat.
For resumable groups, `armed` means a pending event and a loaded macOS
checker. It does not confirm chat delivery. A saved registration can return
`armed: false` on a background error or when events have already been sent.
Inspect the event state before retrying.

`followup register FILE --json` accepts one strict `gpuops.followup/v1` JSON
document (or `-` for stdin). It contains either `batch_id` or `jobs[]` (`run_id` and optional
`server_id`), an optional `target` (optional `harness`, `session_id`,
`workspace`), `mode`, `action`, string-valued `context`, `resume`, `notify`, and
optional `name`. `mode` is `per_job` or `all_terminal`. Success, failure, and
cancellation all satisfy a member's terminal boundary. Members may resolve to
different servers.

When `resume` is true, `ORCA_STRUCTURED_SESSION=1` selects `orca-chat`
before any nested provider. The Mac needs a configured `orca-chat` adapter.
Automatic targeting requires a valid `ORCA_AGENT_SESSION_ID`. Elsewhere the
session comes from `CODEX_THREAD_ID`, `CLAUDE_CODE_SESSION_ID` with the
desktop entry point, or `ANTIGRAVITY_CONVERSATION_ID`. An explicit harness
selects its own route. Conflicting same-harness session IDs are rejected. Antigravity
defaults to the conversation's project root and permits an explicit project
subdirectory. Other workspaces default to the current directory. `resume: false`
does not require or discover a session.

`resume` independently controls Harness delivery. `notify` is `none`,
`terminal`, or `analysis_complete`; the last requires session continuation and
a completed analysis summary. `resume: false` records an observation without
Harness delivery. Non-`none` registration requires client-side follow-up SMTP
settings installed with `followup configure --email-config FILE --json` (or the
local Worker-alert SMTP fallback).

Registration enables follow-ups and loads the shared macOS checker when work
is pending. `followup disable` pauses further claims and mail attempts while
retaining records; an already-started send may finish. `followup enable`
resumes pending work. `retry` and `complete` preserve the switch: when paused,
their result explains that `followup enable` is needed to process pending work.
`followup check --json` runs a follow-up-only round, honors this switch, and
returns `round_in_progress` if the shared nonblocking round lock is held.
Registration still requires macOS. `followup capabilities --json` returns the
registration/event API versions, modes, notification phases, adapter
capabilities, email configuration state, `background_platform`, and
`codex_unloaded_session_wakeup: false`. `detected_harness` identifies the
automatic route when one is detected. `origin_error` explains a missing
adapter or an invalid or ambiguous origin. This check exposes no session
ID and sends no message. `followup schema --json` returns the registration
JSON Schema.

`followup adapter NAME FILE --json` installs an external adapter definition
with `command[]` and `idempotent`. The adapter receives one
`gpuops.completion/v1` JSON document on stdin and must return a
`gpuops.delivery/v1` acceptance document with matching stable `event_id` and a
durable `receipt`. The request includes `group_id`, target, mode, action,
context, job snapshots, message, and `trigger_job`; `trigger_job` identifies the
member for `per_job` and is `null` for `all_terminal`. Adapter acceptance is not
model receipt or completion. The exact request/response contract, timeout, and
idempotency limits are in [the follow-up contract](FOLLOWUPS.md). A configured
adapter does not establish original-session support; custom continuity is
reported as `unverified`. `codex-desktop`, `claude-desktop`, and `antigravity`
are reserved built-in names. Their tested boundaries are documented separately.

`register`, `show ID`, `acknowledge ID`,
`complete ID --summary TEXT`, `stop ID`, and `retry ID` return `ok` plus the
result. `show` and `stop` accept group or event IDs; ACK, completion, and retry
use event IDs. Built-in routes and Orca chats infer the session for ACK,
completion and retry. Other external adapters require `--session`. Supplied
IDs must match both the saved target and any detected current session for
that harness. `--session` only validates routing. `acknowledge` additionally
returns `first_receipt`: true only when this call first marks the event received,
false for an already received/completed event. A delivered duplicate must stop
when this flag is false. The flag is not persisted in the event schema.

Use `followup show ID --receipt-only --json` for a read-only check. An event
returns `id`, `status`, `received_at` (nullable) and `needs_user`. A group
returns `id`, `status`, `job_count`, `event_counts` and `needs_user` across
its events. Either view can include `has_errors: true`. Inspect the regular
view for details. The receipt view omits actions, session IDs, context,
outcomes, summaries, and `first_receipt`. It cannot claim an event or
authorize analysis. Use only one of `--receipt-only`, `--context-only`
and `--full`. For a missing or unreadable record, all four `show` views
return a short error without paths or nested field names. A readable group
still reports its other events. A damaged event appears as `invalid` with
its ID and a short error in ordinary and full views. The receipt view counts
it as invalid and the context view reads only the group. If the event has
yet to be created, check its group ID. For an interrupted ACK, follow
the [receipt recovery steps](FOLLOWUPS.md#check-a-missing-receipt).

`list` pages the newest groups and ungrouped events together. `total` counts
each group once. `groups[]` summarizes member and event counts. `followups[]`
covers events without a readable parent. `event_counts` covers all events
regardless of page. `invalid_records[]` lists unreadable filenames.
Use `list --run-id RUN_ID` for exact matches or `list --full` for the
previous export, including detailed errors and grouped event snapshots.

`register` returns group ID, status, mode, job count and delivery settings.
`show GROUP_ID` includes members, events and completion state. `show EVENT_ID`
includes outcomes and the requested action. With either ID, `show --context-only`
returns just `ok` and the saved `context` map. Add `--full` instead for the saved
message, job, adapter receipt and detailed mail state. The first compact ACK
includes `workspace`, `action`, `mode`, compact `outcomes` and `complete_command`.
It includes a shared `batch_id` when available for the whole group.
For groups over ten jobs, `counts` covers all members and `outcomes` contains
at most ten exceptions. Use `details_command` for optional context and whenever
`omitted_outcomes` appears. Duplicate ACKs omit the action and can include a
summary preview. Completion, stop and retry return concise receipts.
Explicitly stopping the group yields
`stopped`; stopping only events derives `delivery_stopped` when all are stopped
or `partially_stopped` while another planned event remains active.
`queued` means only transport acceptance (Claude: completed socket write);
`received` and `completed` are
explicit target-session ACKs. `observed` means no Harness continuation was
requested. None of these states changes experiment status.

Uncertain built-in or non-idempotent adapter delivery requires inspection before
explicit retry. An adapter marked `idempotent` is trusted to deduplicate the
stable event ID and may be retried automatically; GPUOps does not verify that
claim. The existing Codex Desktop loaded-chat limitation remains: queue
acceptance does not wake an unloaded original chat. Claude/Antigravity live
acceptance and unverified restart scenarios are listed in [FOLLOWUPS.md](FOLLOWUPS.md).

## Job lifecycle and execution results

Active states are `queued`, `leased`, `starting`, `running`, and
`cancel_requested`. Terminal states are `succeeded`, `failed`, and `cancelled`.
`job.status` determines completion. `job RUN_ID --json` can also include the
last reported step in `explanation.details.progress`, even on failure.
See [job progress](PROGRESS.md#job-query) for freshness and phase ETA.
When the program emits [compute records](COMPUTE.md), `explanation.details.compute`
gives the phase average in TFLOP/s, the per-card mean and, for known peaks, MFU.
Use `compute.phases` to compare cumulative work by phase and precision.
Check `possibly_incomplete` before quoting totals. Recap never reads training logs.

For successful jobs with result evidence, `explanation.next_action` is
`read_result` for an updated result and `verify_result` for other result
states. Verify the actual artifact before using it. A healthy running job
can suggest `wait`. These hints do not change the job or retry anything.

`cancel RUN_ID --reason TEXT` saves `cancel_requested_at` and the optional
`cancel_reason` in the same queue write as the first accepted cancellation.
The timestamp is independent of `finished_at`. Repeating the request leaves
the first values unchanged, even if it originally had no reason. Calls on
already terminal jobs have no effect. Older records have no request details.
Any supplied reason must contain non-whitespace text and be at most 500
characters. Keep it safe to display in follow-up receipts.

`cancel`, `job`, `batch`, `wait`, `recap` and Follow-up outcomes include
these fields when present. `failure_reason` remains separate. Queue and history
summaries stay small. Read `job RUN_ID --json` for the request details.

Full records returned by `job --full` include nullable `exit_code` and `launch_error`:

- `exit_code: 0` is an observed successful process exit.
- Positive exit codes identify process failure; a negative POSIX return code
  indicates termination by that signal number.
- `launch_error` describes a captured failure to start or supervise the process.
  A nonzero exit code by itself does not distinguish a launch error from an
  application error.
- `null` means no structured evidence is available. This includes historical records,
  queued jobs cancelled before launch, and a supervisor
  that disappeared without recording its result. Do not reconstruct an exit
  code by parsing `failure_reason`.

A finished supervisor receipt can precede the final result. The Worker waits
for both process groups to exit. If the result is still missing, the running
job becomes `failed` with a null exit code and releases its allocation.

`failure_reason` remains a human-readable explanation. Summary/history records
need not carry execution-result fields; query `job RUN_ID` for details.

RPC responses and stored job records contain nullable `exit_code` and
`launch_error` directly in `job`. There is no separate `execution_result` field.
Deployment rollback still checks whether the target can read current records.
A terminal `job.console_incomplete: true` reports a gap in console capture
under disk pressure. Use the experiment's own metrics and checkpoints for
analysis. A false value gives no guarantee about rotation or older jobs.

Successful `logs --json` responses include the same `console_incomplete` flag.
It is independent of `truncated`, which only compares the requested tail with
the retained files. Plain `logs` prints the warning on stderr and leaves
the output stream available for analysis.

## Output disk checks

The optional `resources.output_disk` object contains an absolute POSIX
`directory` on the selected server and a positive integer `min_free_mib`.
Omitting the object skips these checks. The Worker measures the filesystem
when it accepts a new request and again before allocating GPUs. Host selection
precedes the first measurement. Local `validate` checks only the schema.

`job.output_disk_at_submission` contains the first measurement. A batch returns
it under `submissions[].output_disk_at_submission` for jobs with a request.
Recovery returns the original sample. Each measurement contains the request,
`status` (`ready`, `low` or `unavailable`), `required_mib` including other jobs
on this device, `free_bytes` (nullable) and `error` (nullable).

`low` and `unavailable` leave an accepted job in the queue. A current
`job RUN_ID --json` explanation can report `insufficient_output_space` with
`free_disk_space`, or `output_disk_unavailable` with `check_output_directory`.
The live measurement is under `explanation.details.output_disk` when assessed.
Running jobs keep their lifecycle status. See [checkpoint protection](CHECKPOINTS.md)
for sizing and training code.

## Batch submission

`gpuops submit baseline.json candidate.json --json` processes manifests
independently in argument order. It continues after an item fails. A single
file returns the submission receipt above. A batch returns one `submissions[]` entry
per file with `file`, `ok`, `submission_state` and the run and server IDs when
available. Accepted entries are durable and include `reconciled` when true.
Use `--full` for explicit flags on every accepted entry. Failures use the normal submission error fields. Preserve
`journal_warning` and `recovery_command` when present.

Each finished item prints its position and state to stderr. Failed items,
text mode and `--full` include the filename and run ID. Stdout remains one JSON document.
`outcome` is `success`, `partial` or `failed`. Only complete success exits 0.
Recover uncertain entries with their original IDs. Repeating the entire
batch creates new runs. `--email` and `--server` apply to every file.
Use `-` at most once. `--run-id` applies to a single file outside a batch.

## Experiment batches and project review

For multiple files or explicit `submit --batch ID`, the controller first saves
the full plan, including a new run ID per input, the parsed manifests, overrides
and any input errors. It prints the ID on stderr before contacting a server.
The plan lives under `~/.local/state/gpuops/control-journal/batches/`.
Other Agents on that controller can read it. Remote-only submissions do not
create local plans. Use `batch list` to recover a lost ID.

- `submit extra.json --batch ID` creates a named batch or appends new runs.
  For a staged comparison, choose a fresh name on the first submission and
  reuse it for new members on the same controller, even across servers.
  Its `count` covers the expanded plan and `submissions[]` covers the new
  entries. `gpuops.batch_id` and `gpuops.batch_index` are controller-owned
  metadata. A new submission discards these keys from copied manifests.
- `batch ID` uses one watch request per server for up to 500 jobs. Each row has
  a one-based `index`, `submission_state` (including `not_submitted`), and a
  separate execution `status`. Inspect `incomplete_indices` even on exit 0.
  A remote status with an unknown local receipt still needs reconciliation.
  Observation errors appear in `unavailable_indices` and cause exit 1.
- `batch ID --metrics --json` adds `jobs[].metrics` on observed runs via the
  same grouped request. `job_gpu_hours` counts allocated cards times runtime,
  including overlapping allocations. A job that never started has zero hours.
  Other fields depend on evidence. Check `memory_peaks`, `progress` and
  `compute.phases`. Use `--full` to also see the latest compute interval.
  Active runs use a bounded log tail. Terminal runs use saved summaries only.
  Compact job and batch JSON keep the last 32 phase rows per job. If
  `omitted_phases` is positive, use `--full` to read every phase.
  `report_status: none` indicates a completed scan with no usable reports.
  `not_saved` can mean an older run or a pending or failed summary write.
  Try `job RUN_ID --json` to inspect retained logs in that case.
  `partial` and `unavailable` signal incomplete or missing evidence.
- `batch resume ID` uses the saved plan even if input files have changed.
  It returns accepted receipts from the journal, queries pending entries at
  their saved destinations before any retry, and submits unsent entries in
  order. Jobs already accepted, including failed or cancelled jobs, stay
  untouched. Host selection for an unattempted automatic job happens on
  first attempt. Invalid inputs retain their errors. Correct them and append
  new manifests explicitly.
- `wait --batch ID` and registration by `batch_id` snapshot the current plan.
  Both reject valid entries without confirmed receipts (`batch_incomplete`).
  Invalid inputs have no jobs and are listed in `skipped_indices`. With no valid
  inputs the command fails. Later additions require their own wait.
- Use `metadata` strings `purpose`, `variant`, `seed` and `result_path` to
  describe the experiment. Read `observation` on batch, wait and `recap --full` job rows,
  or `explanation.details.observation` on `job`. Read [job health and result
  checks](JOB_HEALTH.md) before interpreting them. A file changed after a
  job ended is flagged as `changed_after_finish`. Time and size cannot prove
  that a particular experiment wrote valid results.

`recap --since 24h` includes active jobs and those finishing within the
window, once per server and run ID. Durations accept s, m, h or d. The
controller requests each server in parallel. Its first response includes
the active queue and up to 1,024 terminal jobs inside the indexed time range.
Older pages are fetched independently per server. Offline servers, unavailable job details
or unreadable local records produce a partial response and exit 1. The Web
console uses `GET /api/v1/recap?since=24h` on demand.

All project counts and totals cover the whole window. The CLI pages jobs
across projects, active first, then issues first within active and finished
work. Notes have the same page size and offset, with open decisions first.
Each project exposes `count` and `note_count`. A non-null `next_offset`
indicates more jobs or notes. The page returns at most ten jobs and ten
notes by default across all projects, grouped by project in the response. Job rows include `health` and `result` statuses
when available. A common `purpose` is shared at project level. Long purpose
previews carry `purpose_truncated`. Use `recap --project NAME --full` for
all observations, notes and per-project usage breakdowns.
Times are clipped to the window. `job_gpu_hours` adds elapsed running time multiplied by allocated
cards. `card_hours` counts simultaneous runs on the same server and card only
once, using its UUID or the allocated index when absent. Each project applies
this union independently, so adding projects can overcount fleet occupancy.
`sharing_allowed_gpu_hours` counts jobs submitted with sharing enabled.
Status and server breakdowns count per-job GPU hours. These are managed
allocations, independent of utilization or power. `wait_hours` sums time from
submission to start or, if never started, the end of the observed interval.
Recap prefers the supervisor's actual exit time when it matches this run and
launch, and falls between start and observed completion. The queue, history
and history cursors retain their original timestamps. Without a matching
result, the Worker observation time may include downtime. If a matching
supervisor reports exit before the queue catches up, `supervisor_exited_at`
stops the accounting clock. The job keeps its queue status until reconciliation.
An unavailable Worker with such exits produces a partial report. After recovery
an older failure may fall outside the requested window because its true end
time is used. Widen the window to include the outage.

### Workload accounting

Set optional `metadata.workload` to `training`, `evaluation`, `inference` or
`other`. New submissions reject other values. Recap groups old unknown and
absent labels under `unlabeled`. One label covers the entire job including
validation inside training. Submit a separate evaluation for distinct accounting.
Retries and failed attempts consume time and count individually.

`totals.by_workload` and each full project map observed labels to `count`,
`card_hours` and `job_gpu_hours`. Each label applies the device union separately.
A training and an evaluation job sharing a card for one hour each contribute
one hour to their own category and one hour to the overall total.
`labeled_percent` is the share of summed job GPU hours with a known label,
undefined without running time. Until coverage is complete, reported training
hours are a lower bound on tagged and untagged training combined.

Use `gpuops recap --since 30d --summary --json` for whole-window totals and
a compact row for each project with jobs, sorted by project name. This skips
result path checks, health history, queue wait details and chart generation.
It retains the same time and allocation accounting, including supervisor exit
times. Use the regular recap to inspect results, jobs and notes.
Project rows include `training_card_hours` when labeled training exists
and `failed_job_gpu_hours` for positive failure cost. Undefined coverage is
omitted. The same partial-result and exit rules apply. This excludes `--full`,
`--limit` and `--offset`.

### Reported model FLOPs

Use `gpuops recap --since all --project NAME --summary --json` to cover
all retained jobs in a project. The range starts at the first visible job
creation. The default window remains 24 hours.

`totals.compute` and `projects[].compute` are independent of CLI pagination
and available in both normal and summary views. The Worker sends only a
status and an optional count per eligible run. Recap never parses logs.

- `flops` sums saved phase counters for jobs that started and finished.
  A window includes exits at or after its start confirmed by each Worker
  when it reads the records. This includes jobs that finish during the request.
  Each run contributes its entire count once, including failed, cancelled,
  retried and shared runs. A sum is `null` when no count is usable or
  the result exceeds the numeric range.
- `by_workload` and `by_status` break this sum down by job label and terminal
  status. A training job can include evaluation. Values are operation counts
  over all ranks.
- `jobs` counts mutually exclusive categories. `reported` and `incomplete`
  contribute to the sum. Check `incomplete` for gaps and ambiguous counters.
  `none` has no usable reported work, `not_saved` has no usable saved summary,
  and `implausible` covers invalid data or a known above-peak reading in any
  phase. These last three categories contribute no count.
- `coverage_percent` is the share of full-run job GPU hours belonging to
  contributing jobs, among started jobs that ended in the window. It is null
  when the denominator is zero. Overlapping jobs count separately. Even 100%
  coverage cannot establish that every operation was reported exactly once.
- `started_before_window` counts eligible runs crossing the left boundary.
  `running_excluded` counts launched runs awaiting a terminal outcome.
  GPU hours are clipped to the window, so dividing FLOPs by those hours
  can misstate throughput. Check fleet `partial` separately from coverage.

The Web response and `--full` include `top_failures` and `trend` at the root
and on each project. They rank up to three failures with positive windowed
job GPU hours. Each trend point reports `card_hours` and `training_card_hours`
for its own half-open UTC interval. Windows up to 48 hours use clock hours,
then calendar days, grouping longer windows into at most 91 buckets. The two
edge intervals can be shorter. A zero for tagged training says nothing about
unlabeled jobs.

`batch note ID --summary TEXT --needs-user` and `followup complete EVENT_ID
--summary TEXT --needs-user` flag a decision. Replace the batch note without
the flag, or use `followup resolve EVENT_ID` after the decision. A recap
includes unresolved decisions even for older jobs. With an explicit server
filter it includes only notes linked to the selected job rows. The original
chat's prompt, command and other metadata are omitted from this view.

## Job diagnostics

`job RUN_ID --json` and the Web detail page expose the following optional
observations. They do not affect scheduling or the recorded exit status.

- For failed jobs, `explanation.details.failure` contains a fixed `category`
  and `evidence` code. `explanation.next_action` gives the suggested check.
  The Worker prefers launch and supervisor errors, then inspects the final
  64 KiB of the progress log tail for a terminating Python traceback. It can
  identify CUDA OOM, disk or quota exhaustion, missing files, permissions and
  missing modules. For a recognized Python exception with no more specific
  cause, `python_exception` reports only the built-in class as evidence.
  Inconclusive evidence yields `unknown`. Check `logs` for
  the actual error. No console text is copied into the hint or notifications.
- `explanation.details.memory_peaks[]` lists `gpu_index`, `observed_peak_mib`,
  `samples` and `max_gap_seconds`. The gap includes time from launch to the
  first sample and from the last sample to the query or finish. A null peak
  means no valid sample. Without a recorded observation the array is absent.
  The Worker reuses normal GPU samples (about five seconds apart), matching
  the assigned device and process group leader identity. For separate
  groups it follows the leader's parent chain to the verified launch process.
  Short spikes and groups with no verifiable ancestry may be missed. Treat each peak as a lower
  bound. No historical data is reconstructed.
- A manifest's optional `metadata.revision` string appears as `code_revision`
  on job, batch and recap summaries. Identical batch values may appear once
  at the top level. The queue's integer `revision` counts record updates.
  GPUOps does not verify the submitted string against a checkout.

## Queue wait observations

`job RUN_ID --json` can include `explanation.details.queue_wait`. For the
current blocker and recommended action, use `explanation.code` and
`next_action`. The historical counters come from the scheduler's existing
samples and checks.

- `wait_seconds` spans submission to lease or cancellation before a lease.
  For a queued job it ends at the saved sample time `as_of`. Starting a
  process after leasing takes additional time.
- `blocker_seconds` assigns each observed interval to its preceding sample.
  A key such as `external_process+gpu_occupied` counts the interval once
  when different cards had different blockers. Do not split it across keys.
- `unobserved_seconds`, when present, includes time before the first sample,
  across Worker restarts or gaps over 75 seconds, and other uncovered time.
  Counters are saved when a duration first accrues, on changes or departure,
  and about once per minute while the same blocker persists. A job leased
  immediately or lacking recorded intervals has no `queue_wait`.

| Observed blocker | Evidence |
| --- | --- |
| `not_before`, `deadline`, `host_mismatch` | The scheduling window or server did not match. |
| `output_disk_unavailable`, `insufficient_output_space` | The output directory could not be checked or lacked free space. |
| `gpu_status_unavailable`, `gpu_not_found` | Samples were missing, invalid or stale, or a requested card was absent. |
| `awaiting_confirmation` | Two suitable GPU samples were not yet available for the lease. |
| `gpu_occupied`, `external_process`, `gpu_not_idle` | Managed allocations, observed processes without managed allocations, or other signs of GPU activity prevented a lease. |
| `insufficient_free_memory`, `insufficient_total_memory`, `gpu_job_limit_reached` | Free memory, physical capacity or remaining job slots were insufficient. |
| `insufficient_gpu_count`, `cuda_unavailable`, `lease_conflict` | Too few devices were present, CUDA checks failed or the lease could not be acquired. |

`recap` groups **jobs created within the window with saved observations**
in `totals.queue_wait` with `jobs`, `wait_seconds` and `blocker_seconds`.
Use `--full` for per-project and per-job counters. The existing `wait_hours`
includes other jobs, clips time to the window and counts through process start.
Use the matching `queue_wait.wait_seconds` when computing observed shares.

## Submission identity and recovery

`submission_state` is one of:

- `accepted`: the remote queue confirmed durability. Keep this Run ID even if a
  `journal_warning` says local bookkeeping needs repair.
- `not_accepted`: the attempt was never sent or was definitively rejected.
  If saving the pending journal fails, the client returns `io_error` with
  the chosen run and server IDs. Fix local storage and retry with the same ID.
- `unknown`: acceptance was not established. Reconcile the existing Run ID;
  creating another submission can run the experiment twice.

`gpuops submit JOB_FILE --run-id ID --json` reuses an explicit identity. Retrying
the same identity and payload is idempotent. Reusing an identity with different
input is a conflict. A new `submit` without `--run-id` creates a new experiment,
even if its manifest is identical. Run IDs and records are preserved in history.

`reconcile` uses the journal on the client that submitted the task. Mac/Linux
controller and server-local journals are separate. A successful submission is
not dependent on the submitting Agent remaining connected. Worker recovery
reattaches to recorded execution; it does not automatically rerun an interrupted
experiment from the beginning.

## Shared GPU requests

Manifest `resources.exclusive` defaults to `true`. Set it to `false` for jobs
that may share every allocated GPU. `memory_mib` is per GPU and must be positive
for a shared request. Each managed job reserves at least its requested memory
until release. Excess observed usage and external GPU processes reduce the
available budget. Exclusive and shared jobs cannot occupy the same GPU.

- `status --json` reports `data.max_jobs_per_gpu` once per host and
  `data.gpus[].capacity` with `jobs` when occupied and `available_memory_mib`
  (nullable when sample evidence is insufficient). Each job has a `run_id`, `exclusive`, and per-card
  `memory_mib`. The card's existing `memory.used` remains physical usage.
  Plain `status` shows telemetry for all GPUs. Its allocation table lists only
  cards holding GPUOps jobs and appears when at least one card has a job.
- `queue --json` includes `exclusive`, `memory_mib`, unstarted jobs' explicit
  `requested_gpus` and any `allocated_gpus`. Use `--full` for physical UUIDs.
- `job RUN_ID --json` shows allocated indices in `job.allocation.gpu_indices`
  and other jobs sharing a card in `explanation.details.gpus[]`.
  `--full` includes UUIDs and the job itself on each card.
- A queued job can report `gpu_job_limit_reached`, `insufficient_free_memory`,
  `gpu_occupied` or `unknown`. Read the blocker index lists and
  `explanation.details.blocked_gpus` for card budgets and slot limits.
  Use `--full` for each card's blockers and jobs.
- A blocker is a current observation. Follow `explanation.next_action`.
  For memory pressure, `wait` means running work or reservations can free
  suitable capacity. `adjust_resources` means too few eligible cards can
  meet the per-card request even at total capacity. Known undersized GPUs
  appear in `details.insufficient_total_memory_gpu_indices`. An unknown
  total alone never proves a card is too small. `inspect_gpu_status` asks
  for more evidence, for example when free memory is low on an idle card.

## Temporary holds and automatic placement

In `status --json`, a GPU's `hold` belongs to the Worker account. A fresh
sample matching the live helper and the current `holding` request exposes
two estimates under `hold`. `available_after_release_mib` is usable memory
after removing that process group's measured use and accounting for other
reservations. It is zero when an exclusive lease or the job limit blocks
sharing. `exclusive_after_release` indicates whether the card would be idle
and free of managed allocations. Check the requested MiB separately.
Missing estimates convey no handoff evidence. Physical memory, process
count, idle state and current capacity are unchanged.

For multiple candidates, `resources.host: "auto"` ranks hosts by whether
the entire GPU request fits now, fewer GPUs demanded by queued, leased
and starting jobs, then more verified holds the job could use. A partial
fit gets no reuse preference. Ties favor fewer active jobs, more available
cards and finally server ID. The controller recomputes capacity with the
queue returned during inspection. The Worker still decides the lease.
Explicit hosts and GPU indices retain their meaning.

## Resource and trust boundary

Use one Worker and queue per trusted Unix account on a server. Its leases
coordinate the tasks in that queue. GPUOps observes other users' GPU processes
but cannot atomically reserve hardware against another user's Worker or a
directly launched command. `CUDA_VISIBLE_DEVICES` selects devices for cooperating
programs; it is not a permission boundary or system-wide exclusive GPU lock.

The Agent prepares code, runtime environments, data, and checkpoints before
submission. GPUOps schedules the command already present on the selected server.
Keep automatic GPU selection as the default, and use the resource scope the
user has authorized. No additional per-GPU authorization step is required.

## Background observation RPC

The internal `watch` method is the read-only batch interface used by `wait` and the Mac
background checker. It returns Worker readiness and full records for at most
500 requested run IDs in one SSH call. An empty list is allowed for Worker-only
checks. The optional `observations[run_id]` map holds `health`, up to eight
`health_history` transitions, and `result` as available. Missing records are
null and unreadable records carry an item-level error.
Malformed run IDs reject the request. Worker readiness is reported separately
from saved task state, so a stopped Worker does not hide completed tasks.
The `worker.output_disks` map comes from a fresh, validated running or
degraded heartbeat. A missing or stale sample yields null.

`gpuops background status --json` only reads local state and launchd status.
It reports independent alert/follow-up switches, whether the checker is loaded,
and the last round's time, duration, SSH calls, server/job counts, pending work
and errors. The live `unacknowledged` count tracks events in `queued`.
These messages await a receipt and stay out of the checker's pending work.
`io.gpuops.background` runs every 60 seconds while alerts are enabled
or enabled follow-ups have work to do. With alerts disabled and no follow-up
work, it unloads itself. Pending delivery or mail alone does not query servers.
Each round deduplicates jobs and shares one `watch` request per server (up to
500 jobs; larger sets use more batches). Ordinary polling never invokes a model.
