# Completion groups and original-session follow-ups (experimental)

GPUOps can persist completion intent for one or more jobs, observe terminal
results across registered servers, and independently deliver:

- a completion event to a selected Harness session;
- a human email when the experiment reaches a terminal state; or
- a human email after the Harness records its analysis as complete.

GPUOps does not invent the research task. The caller supplies `action`, optional
string-valued `context`, the job references, and the routing target. GPUOps
observes execution results and carries that caller-provided material to the
target; the original Agent remains responsible for reading saved evidence,
performing the analysis, updating research records, and reporting findings.

Codex Desktop and the shared 0.4 checker passed live acceptance on
2026-11-13–14, including a cross-server group and user-confirmed analysis email.
On 2026-11-15, Claude Code Desktop and Antigravity also continued their original
test chats, recalled earlier context, read saved fixture metrics, and displayed
analysis in those same desktop conversations. See the desktop boundaries below
for the exact tested scope; these integrations remain experimental.

## Choose one way to resume the chat

`submit` starts no follow-up. A turn that stays active or an Agent background
task or trigger that will resume this chat already covers completion. Skip
registration in that case. Otherwise register a single group, save its ID,
and let the checker wait. An initial check for launch failures is compatible
with either approach.

Use one `all_terminal` group for a comparison. It waits for every member,
including a slow or queued one. Use `per_job` when each individual result
needs a separate action. Ten jobs in this mode can queue ten messages.

When switching to a native wait, stop the pending group first. When switching
to GPUOps, stop the native wait first. Stopping a group cannot recall queued
messages. If a message arrives after analysis, acknowledge it in the original
chat and use the existing analysis for completion. Skip duplicate deliveries
when `first_receipt` is false.

## Register work

After the intended submissions are accepted, choose one of the following
commands from the original supported chat on macOS.

```sh
gpuops followup register --batch BATCH_ID --json
gpuops followup register --run-id A --run-id B --action "Compare validation scores" --json
```

Both commands return immediately after registration. Omit `--action` to
review the results or failures in the agreed scope. With run IDs, an optional
`--server ID` applies to every member. Each shortcut requests one event
when all members finish, including failures and cancellations. Later batch
submissions are excluded. Check `skipped_indices` for invalid manifests.

When `armed` is true the checker is loaded and has pending work. End the
turn and leave waiting to GPUOps. A false value can mean the event has
already progressed. Check status first. If `background_error` is present,
retry the same command. Repeating a registration with the same members in
the same chat and workspace preserves the original action by default.
A different explicit action is a conflict. Check `existing_followup_ids`
before relying on overlapping registrations. Only an ACK confirms receipt.

Use a document for a named group, per-job delivery, email, extra context
or an explicit destination. Use a flat JSON object of string keys and
string values for `context`. Put instructions in `action`. For a simple
request the registration shortcuts accept `--action TEXT` directly.

```sh
gpuops followup register examples/followup.example.json --json
# Use - instead of a path to read one JSON document from stdin.
```

```json
{
  "api_version": "gpuops.followup/v1",
  "name": "ablation-round-1",
  "jobs": [
    {"run_id": "baseline-01", "server_id": "gpu-a"},
    {"run_id": "candidate-01", "server_id": "gpu-b"}
  ],
  "mode": "all_terminal",
  "action": "Compare the saved metrics and report the conclusion in this chat.",
  "context": {
    "research_question": "Does the candidate improve validation accuracy?",
    "metrics_file": "metrics.json"
  },
  "resume": true,
  "notify": "none"
}
```

You can replace the entire `jobs` field with `"batch_id": "my-comparison"`.
Registration snapshots accepted entries on this controller. It rejects
unconfirmed submissions and reports invalid manifests as `skipped_indices`.
Appending jobs later does not change an existing group. A saved event carries
the result check observed when each job reached its terminal state.
Refresh these snapshots before analysis using `batch ID` or `job RUN_ID`.
When multiple members use the same output path on one server,
`result_path_reused` warns that the latest file may belong to a later run.

Add `--needs-user` to `followup complete EVENT_ID --summary TEXT --json` to
highlight a decision in the project recap. Use `followup resolve EVENT_ID --json`
to clear that flag without changing the conclusion or sending another message.

Each `jobs` entry requires a `run_id`. `server_id` may be omitted when this
client's submission journal records the original destination; otherwise it is
required. A supplied server cannot conflict with the journal. Members may span
different registered SSH servers.

Omit `target` when registering from a supported chat.

| Harness | Session source |
| --- | --- |
| `orca-chat` | `ORCA_AGENT_SESSION_ID` when `ORCA_STRUCTURED_SESSION=1` and the Mac has an `orca-chat` adapter |
| `codex-desktop` | `CODEX_THREAD_ID` |
| `claude-desktop` | `CLAUDE_CODE_SESSION_ID`, with `CLAUDE_CODE_ENTRYPOINT=claude-desktop` |
| `antigravity` | `ANTIGRAVITY_CONVERSATION_ID` |

An ambiguous or missing origin requires explicit `target.harness` and
`target.session_id`; GPUOps never guesses from the project directory. Explicit
values cannot contradict that Harness's current session. Other external
adapters require an explicit target. `resume: false` needs no session discovery.

`target.workspace` defaults to the current directory for Codex and Claude. For
Antigravity it defaults to the original conversation's project directory from
`get-conversation-metadata`; an explicit directory may be that root or a
subdirectory. It must exist locally. `action` is required when `resume` is true.
`context` is an optional
map of strings; it is passed through as context, not interpreted as new task
instructions by GPUOps.

Registration is durable and idempotent. A named group is matched by name plus
Harness/session/workspace; an unnamed group is matched by its members plus that
target. Repeating the same definition returns the existing IDs. Changing its
members, action, mode, notification, resume flag, or context is rejected. A
stopped named group needs a new name.

Registration enables follow-ups and starts the shared macOS LaunchAgent,
`io.gpuops.background`, when work is pending. It checks every 60 seconds and
shares each server's `watch` query with Worker alerts. Registration and
automatic scheduling require macOS.

## Group modes and terminal results

Both modes treat `succeeded`, `failed`, and `cancelled` as terminal evidence:

- `all_terminal` preallocates one stable event ID and waits until every member
  is terminal. It then emits one event containing every observed outcome.
- `per_job` preallocates one stable event ID per member and emits that member's
  event as soon as it becomes terminal. Only that member counts in the chat
  notification and first ACK. The event and adapter retain the group snapshot.

An unavailable server, a missing job, or a nonterminal status is not completion.
The error is retained on the member and checked again later. Existing terminal
observations survive checker restarts and events are not recreated.

Use these commands to inspect groups and their planned/created events:

```sh
gpuops followup list --json
gpuops followup show GROUP_ID --json
gpuops followup show EVENT_ID --json
gpuops followup check --json
```

`followup check` runs one follow-up round with the same switch and lock as the
scheduled checker. It skips Worker alerts and exits if another round is already
running. Use `gpuops background status --json` for the last round's elapsed time,
SSH calls, queried servers and jobs, pending work, and errors.
The separate `unacknowledged` count covers queued events still awaiting
receipt. These do not cause retries or keep the checker running.

CLI v2 lists ten recent groups or ungrouped events per page. Each group
appears once. Use `--offset` with `next_offset` for the next page. Use
`show ID` for the action and outcomes. Reserve `list --full` for exporting
history outside the model context. Check `first_receipt` even on a short ACK.
An earlier summary may be abbreviated with `summary_truncated: true`.

### Check a missing receipt

Run `gpuops followup show GROUP_ID --receipt-only --json` to check event
counts before delivery. A preallocated ID can still be `pending` with no
event file. Once the event exists, use
`gpuops followup show EVENT_ID --receipt-only --json` to see whether the
original chat acknowledged it. `queued` indicates transport acceptance.
`received` and `completed` indicate a recorded receipt.

Read the complete JSON and exit code of a registration or ACK before
filtering it. A pipeline can hide a failure or truncate a successful
first receipt. Checking status never claims an event. If the ACK reply was
lost, use the event state to decide how to recover.

| State | In the original chat |
|---|---|
| `sending`, `queued`, `delivery_unknown` | If the message arrived, retry its ACK. Require `ok` and `first_receipt` before starting work. |
| `received` | Check the turn's own history against the event ID and receipt time. Only resume an interrupted analysis when you can confirm this turn claimed it and no other handler is active. Otherwise stop. |
| `completed` | Read the saved summary and reuse it. |

Use `gpuops followup show EVENT_ID --json` to recover the registered task,
its limits and results or an existing summary. For `per_job`, handle only
the triggering member. A second ACK cannot recover the first receipt.

### Check whether jobs already have a follow-up

Before registering or starting another wait, look up the jobs in the local
records. Repeat `--run-id` for a batch.

```sh
gpuops followup list --run-id baseline-01 --run-id candidate-01 --json
```

The result contains only matching registrations and leaves out actions,
context, analysis summaries and SSH hosts. Use `show ID --full` for the full record.
It contacts no server, so job states are those last seen by the checker.

- `groups` lists each group covering a requested job. `jobs` holds the
  matching members and `events` their events. An event that does not exist yet
  is `pending`. If `job_count` exceeds the number of listed `jobs`, stopping
  the group also affects other experiments.
- `followups` lists matching events without a readable group, including old
  single-job registrations.
- `active: true` means an event is still to come, is being delivered, or is
  queued without a receipt. With `resume: false` it never reaches a chat.
  Received, completed, observed and stopped events are inactive. While
  follow-ups are paused, active work stays put until they are enabled again.
- Compare `harness` and `thread_id` with the current session to tell whether
  the registration returns to this chat.
- `unmatched_run_ids` have no readable registration. `invalid_records` names
  each unreadable file by ID. `mentioned_run_ids` lists the requested jobs found
  in its text, and an empty list does not rule out a match in a damaged file.

`show` and `stop` accept either a group ID or an event ID. `retry`,
`acknowledge`, and `complete` operate on event IDs. Stopping a group prevents
future events and stops existing events only before delivery has started; it
cannot recall a message already accepted by a Harness adapter. An explicit
`stop GROUP_ID` reports group status `stopped`. Stopping an individual event
instead derives `delivery_stopped` when all planned events are stopped, or
`partially_stopped` when other group events remain active. Group summaries omit
the saved job/message bodies; use `show EVENT_ID --full` for the full event.

## Session continuation and human notification are independent

`resume` controls Harness delivery. `notify` controls human email:

| Setting | Result |
| --- | --- |
| `resume: true` | Deliver an event to the selected Harness and require explicit receive/complete ACKs. |
| `resume: false` | Record the terminal observation without contacting a Harness. `action` and `session_id` may be omitted. |
| `notify: "none"` | No follow-up email. |
| `notify: "terminal"` | Email when the event's job set reaches its mode-specific terminal boundary. |
| `notify: "analysis_complete"` | Email only after `followup complete` records a nonempty analysis summary. Requires `resume: true`. |

For `per_job`, `terminal` can produce one email per member event. For
`all_terminal`, it produces one group email after all outcomes are terminal.
Email failure does not block Harness delivery, and Harness failure does not
block terminal email. A failed email is retried after 1 minute, then 2, 4, and
so on up to once an hour, so a wrong password does not trigger repeated SMTP
logins every check; `email_error`, `email_attempts`, and `email_next_attempt_at`
show the retry state. SMTP acceptance does not prove inbox delivery.

Configure the client-side follow-up account once:

```sh
gpuops followup configure --email-config smtp.json --json
gpuops followup capabilities --json
```

The SMTP document uses the same schema as other GPUOps mail configuration.
Follow-ups first read `~/.config/gpuops/followup-email.json`, then fall back to
the local Worker-alert email file. Server-side job-completion email remains a
separate Worker feature.

To request an analysis-complete email without also receiving the Worker's
ordinary job-completion email, suppress that job's Worker email at submission:

```sh
gpuops submit job.json --email off --json
```

`--email default` clears the per-job override and uses the Worker's configured
policy. `--email off` suppresses only that job's Worker email; follow-up mail
remains independent. Controllers, server CLIs, and running Workers must use the
same published release. A version mismatch requires upgrading the installation,
without trying an older interface or selecting hosts by optional capabilities.

## Delivery, receipt, and analysis completion

Delivery acceptance and completed analysis are separate states:

| Event state | Evidence |
| --- | --- |
| `ready` | Completion event saved; delivery pending or retrying. |
| `sending` | Adapter invocation in progress. |
| `queued` | Transport accepted the message; for Claude this means the socket write completed, not model receipt. |
| `delivery_unknown` | The process timed out, exited ambiguously, returned malformed output, or delivery was interrupted. |
| `received` | The target session explicitly ran `followup acknowledge`. |
| `completed` | The target session recorded a nonempty analysis summary. |
| `observed` | `resume: false`; the terminal observation was recorded without Harness delivery. |
| `stopped` | Future/pending delivery was stopped; the experiment itself is unchanged. |

The two-line chat message carries status counts and the ACK command.
Only the first successful ACK returns the registered action in the default
view. Keep the task and limits in `action`, with optional background in
`context`. The Agent records receipt and completion separately.

```sh
gpuops followup acknowledge EVENT_ID --json
# Continue only if ok and first_receipt are both true.
# Then read the saved evidence and perform the registered action.
gpuops followup complete EVENT_ID --summary 'Brief findings and record location.' --json
```

For up to ten jobs the ACK identifies each run and flags exceptions. Larger
groups return counts, up to ten exceptions and `omitted_outcomes`. For a large
group run `details_command` to read the original members before comparison.
For a smaller group with saved context the command uses
`show EVENT_ID --context-only --json` to fetch just that context. The same
flag accepts a group ID. Check current results against the original members.
A batch may have grown since registration. Use `complete_command` with your
own summary.

Built-in desktop routes and structured Orca chats infer the current session
for ACK, completion and retry. A conflicting current session is rejected.
Other external adapters need the exact registered session ID.

```sh
gpuops followup acknowledge EVENT_ID --session SESSION_ID --json
gpuops followup complete EVENT_ID --session SESSION_ID \
  --summary 'Brief findings and record location.' --json
```

`--session` validates the ACK route; it does not connect GPUOps to that Harness.
The findings must still be reported through the Harness itself. GPUOps records
the caller-supplied summary and does not independently verify its scientific
content.

`acknowledge` returns `first_receipt: true` only for the first transition into
`received`, determined under the existing record lock. A repeated message gets
`false` and must stop before analysis or notification. The flag is a response
field, not another persisted state. If analysis was interrupted after receipt,
continue it explicitly in the original chat and call `complete`; GPUOps does
not automatically restart already received work.

## Claude Code Desktop and Antigravity boundaries

Both use the existing 60-second checker. No extra daemon, hook, model process,
or polling loop is installed. Neither route changes the desktop's model or
permission settings. The same registration supports `per_job` and
`all_terminal`, with independently selected email timing.

**Claude Code Desktop** uses the original session's Unix inbox socket. Each
attempt looks up its current PID and socket in `~/.claude/sessions/*.json`;
the PID must still exist and the entry point must be `claude-desktop`.
An absent session or failed connection leaves the event `ready` for a later
round. A failed write becomes `delivery_unknown`. A completed write becomes
`queued`; only the original chat's ACK proves receipt. There is no socket ACK
and no automatic resend after a completed write.

The registry and message framing are internal client interfaces. Desktop
5.1231.2 with its embedded Claude Code **2.1.321**, in the user's **Auto**
permission mode, passed idle-chat and loaded-but-unselected-chat tests. The
standalone CLI version is unrelated to that engine. Other permission modes,
including bypass mode that can hold inbound peer messages, are not accepted as
automatic continuation paths.

Normal app restart was also verified after restoring access to `claude.ai`:
the same original chat loaded with a new process and socket, and the adapter
rediscovered it by session ID. That chat registered a cross-server group without
an explicit target, received its completion event, recalled earlier context,
read the already saved remote metrics, and recorded analysis completion in the
original GUI. The analysis email was accepted by SMTP. This reused existing
terminal acceptance jobs; it did not rerun training.

During registration, Claude's Auto classifier first denied the command; the
user authorized it directly in that chat. The subsequent completion message,
ACK, result reads, and completion proceeded automatically. GPUOps neither changes
permission settings nor bypasses permission prompts. A returned peer message
must operate within the user's authorization in the original conversation.
This establishes continuation after the original chat is loaded again, not
automatic app launch or loading an unloaded/archived chat. OS reboot remains
unverified.

**Antigravity** uses the app's bundled `language_server agentapi send-message`.
Each attempt reads a live `~/.gemini/antigravity/daemon/hub_*.json`, temporarily
passes its address and token in the subprocess environment, and checks the
original conversation and project before sending. Tokens are not persisted in
GPUOps records or delivery receipts. Preflight failure keeps `ready`; an
uncertain send becomes `delivery_unknown`. A matching API receipt means
`queued`, not that analysis ran. Version **2.32.1**, in the user's **Turbo**
mode, passed the idle original-chat fixture test and a real Worker acceptance:
two short scalar jobs succeeded on one server, a scheduled job was cancelled
before launch on another, and both `per_job` and cross-server `all_terminal`
groups returned to the original desktop chat. The Agent registered without
`target`, read saved remote metrics, acknowledged three events, and completed
analysis visibly in the GUI. A source-checkout checker round delivered the
events with two SSH queries; the existing scheduled checker sent all three
analysis-complete emails; the user confirmed receiving all three.
The scalar jobs exercised GPU allocation and release, not CUDA computation.
The daemon discovery files
are internal interfaces; other client versions and full app/OS restart paths
remain unverified.

For both routes, inspect the original chat before using `retry` on an uncertain
delivery. They are not idempotent transports. App upgrades may change their
internal discovery formats. There is no fallback that starts a separate CLI
conversation and reports it as the original desktop chat.

## Orca chats

Register from the original structured Orca chat with the same document used
for other clients. GPUOps uses the outer Orca UUID ahead of nested Codex or
Claude IDs. It does not infer an Orca chat from a terminal, a folder or a
provider thread ID alone. Missing or invalid Orca IDs block automatic
registration in a structured chat. If the tool environment supplies no ID,
provide the known original `target.harness` and `target.session_id` explicitly
and use `--session` for receipts. An explicit harness selects its own route. For an explicit Orca ID, a raw UUID or `orca_session_id:UUID`
is accepted and must agree with the current Orca chat.

Session discovery is built into the controller. Delivery uses a configured
[external adapter](#external-harness-adapter-protocol) named `orca-chat`.
In the original chat, run `gpuops followup capabilities --json`. Look for
`detected_harness: orca-chat` and check for `origin_error`. Missing adapter
configuration blocks registration. The capability check does not send a
message. Only a receipt from the original chat proves that the message arrived.

Existing registrations keep their saved routes. In an Orca chat, `wait` can
also warn about an overlapping registration bound to the nested provider.
No re-registration is needed. The original chat can acknowledge and complete
without `--session`. Old messages that supply the matching ID remain valid.

## Codex Desktop boundary

The built-in `codex-desktop` route calls `codex queue --thread ... --message ...`.
The inspected Desktop build discovers external queue changes for loaded chats
and dispatches them when idle. A currently working chat processes the event
after its active turn. GPUOps does not start another model process, change the
chat model or permissions, or use `codex exec resume` as a substitute.

The loaded-chat limitation is unchanged: an accepted queue item does not force
Desktop to load an unloaded original chat. `queued` may therefore persist
without model execution until that exact chat is opened/resumed. Closing or
restarting Desktop, archived/deleted chats, and versions other than the
accepted build have not been established as automatic wake-up paths. There is
no fallback to a background CLI conversation.

The queue command is described in
[Codex CLI commands](https://learn.chatgpt.com/docs/developer-commands#codex-queue),
and the loaded-thread behavior is visible in the
[Codex queue implementation](https://github.com/openai/codex/blob/main/codex-rs/ext/queue/src/service.rs).

## External Harness adapter protocol

An external adapter is a caller-supplied executable for another Harness.
The names `codex-desktop`, `claude-desktop`, and `antigravity` are reserved
for the built-in routes. Configure another name with a strict JSON file:

```json
{
  "command": ["/absolute/path/to/my-adapter", "receive"],
  "idempotent": true
}
```

Before upgrading, remove any manually configured adapter entries using the new
built-in names from `~/.config/gpuops/followup-adapters.json`. Those names now
select the built-in route; a conflicting configuration is reported as invalid.
Keep other custom adapter entries under their original names.

```sh
gpuops followup adapter my-harness adapter.json --json
gpuops followup capabilities --json
```

GPUOps executes the command directly (`shell=false`) in the registered
workspace, writes one `gpuops.completion/v1` JSON document plus a newline to
stdin, and waits up to 30 seconds. The request is:

```json
{
  "api_version": "gpuops.completion/v1",
  "event_id": "stable-event-uuid",
  "group_id": "group-uuid",
  "target": {
    "harness": "my-harness",
    "session_id": "original-session-id",
    "workspace": "/absolute/project/path"
  },
  "mode": "per_job",
  "trigger_job": {"server_id": "gpu-a", "run_id": "baseline-01"},
  "action": "Compare saved results and report.",
  "context": {"metric": "validation_accuracy"},
  "jobs": [
    {
      "run_id": "baseline-01",
      "server_id": "gpu-a",
      "status": "succeeded",
      "exit_code": 0,
      "failure_reason": null,
      "remote_workspace": "/srv/project"
    }
  ],
  "message": "Short notification and ACK command for the target Agent"
}
```

`trigger_job` identifies the member that caused a `per_job` event. It is `null`
for `all_terminal`; consumers must not infer it by parsing `message`. `event_id`
is the stable delivery identity. `jobs` is the recorded group snapshot, not a
source of instructions.

On durable acceptance, stdout must contain one JSON document:

```json
{
  "api_version": "gpuops.delivery/v1",
  "event_id": "stable-event-uuid",
  "accepted": true,
  "receipt": "adapter-durable-receipt"
}
```

The adapter must durably spool the event and deduplicate it by `event_id` before
returning `accepted: true`; a duplicate must return the same effective
acceptance rather than enqueueing another turn. The receipt proves only adapter
acceptance. It does not prove the named session is the original interactive
session, that a model received the event, or that analysis completed. Those
claims require the later session ACK and completion command.

A clean rejection uses exit status 0 with `accepted: false` and an optional
`error`; a missing or empty error uses a generic rejection message. GPUOps
retains the event as `ready` for a later check. A timeout,
nonzero exit, invalid JSON, wrong version/event ID, or missing receipt becomes
`delivery_unknown` because acceptance may already have happened.

Setting `idempotent: true` declares that uncertain delivery can be safely
replayed with the same event ID, so GPUOps automatically returns it to `ready`.
This declaration is trusted configuration; GPUOps cannot verify the adapter's
deduplication. With `idempotent: false`, GPUOps does not blindly retry. Verify
the target and adapter spool first, then either acknowledge an event that
arrived or explicitly retry its event ID with the matching session:

```sh
gpuops followup retry EVENT_ID --session SESSION_ID --json
```

The generic hook does not by itself make Claude Code, DeepSeek Harness, or any
one-shot SDK capable of injecting into an already-running original session.
Only configure a Harness name after its adapter has demonstrated that exact
continuity and visible output behavior. `followup capabilities` reports custom
adapter continuity as `unverified`.

## Local state and ownership

Private controller state is stored under
`~/.local/state/gpuops/followups/`; adapter and follow-up mail configuration is
under `~/.config/gpuops/`. It is not copied to Workers or committed with the
research project.

After a clean check with nothing to deliver or monitor, the checker saves
`.gpuops-idle.json` with run-to-record lookups and the unacknowledged count. The next
round can skip unchanged history while still checking enabled Worker
alerts. Registration, acknowledgement and status updates invalidate this
index before atomically replacing records. Missing or unreadable indexes
fall back to the stored records. Adapter-dependent retries always check
the current configuration.

`gpuops followup disable` pauses new follow-up deliveries and retains all
records. A send already in progress can finish. Use `gpuops followup enable`
or register another follow-up to resume. `retry` and `complete` record the
change while paused and leave delivery for when follow-ups resume. Worker
alerts have their own switch; the shared checker unloads when alerts are off
and there is no enabled follow-up work. Neither follow-up stop nor disable
cancels an experiment. Research Pipeline and other project systems remain separate:
they may supply intent and consume results, but GPUOps owns only observation,
routing, delivery state, and explicit ACK records.
