# Agent CLI contract

GPUOps accepts prepared commands and manages their GPU execution lifecycle. Any
Agent with terminal access can use this interface. The optional Codex skill is
guidance, not a runtime dependency. Commands execute with the SSH account's
permissions; GPUOps does not sandbox untrusted code.

## Versions and compatibility

Run `gpuops version --json` to inspect the installed release and interface names.
GPUOps requires the same published release on the controller, server CLI,
and running Worker. RPC requests carry `release`; a mismatch is rejected with
`version_mismatch` without retrying an older interface. A rejected submission is
not accepted. Upgrade through `gpuops deploy install --server ID --json`.

Deployment, Worker stopping, and read-only diagnostics remain available to repair
an installation. `server list` only reads the local registry; deployment and Worker
status report the installed and running versions. The fixed interface identifiers
remain `gpuops.cli/v1`, `gpuops/v1`, and `gpuops.worker.rpc/v1`; they name the
interfaces, while the published release determines the supported contract.

JSON shapes remain command-specific. Unknown manifest fields are rejected.
Version 0.4.0 removed `queue --all` and hidden `--host` arguments. Use `queue`
for active summaries, `history` for completed tasks, and `job` for one full record.
Use `--server ID` for registered targets, including a submission override;
`deploy --ssh-alias ALIAS` addresses an unregistered SSH host for maintenance.
Web binding uses `--bind`.

## Output and exit status

With `--json`, stdout contains one JSON document, possibly formatted over several
lines. Human-facing output without `--json` is not the automation contract.

- Exit **0** means the requested operation succeeded. `job` can return 0 for a
  successfully queried job whose status is `failed`; inspect the job itself.
- Exit **1** means an operation failed, or a fleet query returned partial results.
  Parse the available JSON before deciding what to do next.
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
| `queue` | `ok`, `outcome`, `view: "active"`, `servers[]` with `server_id`, `online`, `jobs` | Active summaries only; a failed server carries its error rather than proving an empty queue. |
| `history` | `ok`, `outcome`, `jobs`, `projects`, `servers`, `next_cursor` | Recent terminal summaries. Continue using the same filters. |
| `job RUN_ID` | `ok`, `server_id`, `job`, `explanation` | Full task state, execution result when available, and current waiting/failure explanation. |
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

## Experimental completion groups and session follow-ups

`followup add RUN_ID --action TEXT --json` registers one job for the current
Codex Desktop chat and enables a local macOS checker. Routing is persisted on
this client. `--thread UUID`, `--workspace DIR`, and `--server ID` provide
explicit context when it cannot be inferred.

`followup register FILE --json` accepts one strict `gpuops.followup/v1` JSON
document (or `-` for stdin). It contains `jobs[]` (`run_id` and optional
`server_id`), an optional `target` (optional `harness`, `session_id`,
`workspace`), `mode`, `action`, string-valued `context`, `resume`, `notify`, and
optional `name`. `mode` is `per_job` or `all_terminal`. Success, failure, and
cancellation all satisfy a member's terminal boundary. Members may resolve to
different servers.

When `resume` is true, omitted target values come from the original desktop
environment: `CODEX_THREAD_ID`, `CLAUDE_CODE_SESSION_ID` with the desktop entry
point, or `ANTIGRAVITY_CONVERSATION_ID`. Ambiguous/missing identity requires an
explicit target; same-Harness session conflicts are rejected. Antigravity
defaults to the conversation's project root and permits an explicit project
subdirectory. Other workspaces default to the current directory. `resume: false`
does not require or discover a session. `add` remains the Codex-only shortcut.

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
`codex_unloaded_session_wakeup: false`. `followup schema --json` returns the
registration JSON Schema.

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

`add`, `register`, `show ID`, `acknowledge ID`,
`complete ID --summary TEXT`, `stop ID`, and `retry ID` return `ok` plus the
result. `show` and `stop` accept group or event IDs; ACK, completion, and retry
use event IDs. For an external Harness, ACK/completion/retry accept `--session`
and require it to equal the registered session. `--session` validates routing;
it does not establish a connection.

Built-in desktop routes infer the session for ACK/completion/retry and reject
conflicts with the current same-Harness session. `acknowledge` additionally
returns `first_receipt`: true only when this call first marks the event received,
false for an already received/completed event. A delivered duplicate must stop
when this flag is false. The flag is not persisted in the event schema.

`list` returns `ok`, `followups[]` (without saved job/message bodies),
`groups[]`, and `invalid_records[]` (`path` and `error`; other records still
run). Event records add group, mode, context, outcomes, resume/notify, email
(`email_sent_at`, `email_error`, `email_attempts`, `email_next_attempt_at`),
receipt, and summary fields. Group summaries and their event rows omit saved
job/message bodies; `show EVENT_ID` returns the full event. Group summaries
expose members, planned/created events, `all_terminal`, `completed`,
`completion_kind`, and aggregate status. Explicitly stopping the group yields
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
`job.status` is authoritative; a progress record or ETA is not completion.

Full records returned by `job` include nullable `exit_code` and `launch_error`:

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
The one-time 0.4.0 cutover uses its original data backup for failure recovery.

## Submission identity and recovery

`submission_state` is one of:

- `accepted`: the remote queue confirmed durability. Keep this Run ID even if a
  `journal_warning` says local bookkeeping needs repair.
- `not_accepted`: this attempt was definitively rejected. Inspect its error;
  permanent input errors need a corrected request, not blind retries.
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

- `status --json` includes `data.gpus[].capacity` with `jobs`,
  `max_jobs_per_gpu`, and `available_memory_mib` (nullable when sample evidence
  is insufficient). Each job has a `run_id`, `exclusive`, and per-card
  `memory_mib`. The card's existing `memory.used` remains physical usage.
  Plain `status` shows telemetry for all GPUs. Its allocation table lists only
  cards holding GPUOps jobs and appears when at least one card has a job.
- `queue --json` includes `exclusive`, `memory_mib`, `requested_gpus` (null for
  automatic selection), `allocated_gpus` (empty while queued), and
  `gpu_uuids` mapping allocated indices to physical UUIDs. Multiple rows may
  refer to the same physical device.
- On a job holding GPUs, `job RUN_ID --json` lists its cards under
  `explanation.details.gpus[]` with `allocated_index`, `uuid`, and current
  `jobs` (run ID, exclusivity, per-card request). Finished jobs retain their own
  recorded allocation.
- A queued `job RUN_ID --json` can report `gpu_job_limit_reached`,
  `insufficient_free_memory`, `gpu_occupied`, or `unknown`.
  `explanation.details.blocked_gpus` identifies observed per-card blockers,
  jobs, budgets, and slot limits when available.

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

The internal `watch` method is the read-only batch interface used by the Mac
background checker. It returns Worker readiness and full records for at most
500 requested run IDs in one SSH call. An empty list is allowed for Worker-only
checks. Missing records are null; unreadable records carry an item-level error.
Malformed run IDs reject the request. Worker readiness is reported separately
from saved task state, so a stopped Worker does not hide completed tasks.

`gpuops background status --json` only reads local state and launchd status.
It reports independent alert/follow-up switches, whether the checker is loaded,
and the last round's time, duration, SSH calls, server/job counts, pending work
and errors. `io.gpuops.background` runs every 60 seconds while alerts are enabled
or enabled follow-ups have work to do. With alerts disabled and no follow-up
work, it unloads itself. Pending delivery or mail alone does not query servers.
Each round deduplicates jobs and shares one `watch` request per server (up to
500 jobs; larger sets use more batches). Ordinary polling never invokes a model.
