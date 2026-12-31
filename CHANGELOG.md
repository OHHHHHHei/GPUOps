# Changelog

See [release validation](docs/VALIDATION.md) for tested behavior and limits.

## 0.7.9 — Project compute accounting

- Review reported model FLOPs across all retained history or a selected period
  in the Web console and `recap --since all --summary --json`. Inspect coverage,
  missing reports and totals by workload and outcome.
- Recover missing summaries from retained output in short background slices.
  Live job reports take priority. Recaps read saved summaries only.
- Keep 0.7.8 watch requests working while upgrading Workers and the controller.

## Web console update for 0.7.8

- Track running experiments across servers on the GPU overview. Compare the
  stage average with recent throughput and MFU, inspect the trend, and see
  phase progress, ETA, health and slowdowns without opening individual jobs.
- Reuse the 0.7.8 Worker protocol and existing reports. Updating the local
  Web console is sufficient for an existing 0.7.8 fleet.

## 0.7.8

- Compare reported compute, progress, memory peaks and job GPU hours with
  `batch ID --metrics --json`. Ordinary batch reads stay small.
- Save terminal progress and compute summaries outside the scheduling loop.
  Show per-phase FLOPs, throughput, MFU and gaps in the retained evidence.
- Hide valid telemetry before trimming compact JSON logs. Use `--full` for
  the raw tail. Keep malformed reports visible for diagnosis.
- Inspect job manifests with `schema job --json` and structured validation
  errors. Job explanations show phase ETA status and result-aware next steps.
- Update the CLI, Web, Workers and Skill together. In-flight read-only waits
  from 0.7.3 through 0.7.7 remain compatible.

## 0.7.7

- Read up to 1,024 terminal jobs per recap request and filter the requested
  window in the history index. `recap --summary` skips result path checks.
- Compute trends using only the jobs that overlap each interval. The Web API
  sends the assembled recap directly without encoding its rows twice.
- Browse GPU status, job details and project usage in the refreshed console.
  Search across collapsed batches, inspect trends by keyboard, and revisit
  complete history pages without another server round trip.
- Upgrade the controller, Web and Workers together. Existing 0.7.3 through
  0.7.6 waits can continue over the read-only watch interface.

## 0.7.6

- Classify jobs with optional `metadata.workload`. Use `recap --summary` for
  GPU hours with label coverage. The Web recap shows the time series and
  links to the three most expensive failed jobs in the selected window.
- Prefer matching supervisor exit times in recap to exclude Worker downtime.
- Show optional program-reported TFLOP/s and MFU in job details. The initial
  dense peak table covers GeForce RTX 3090.
- Upgrade the CLI, Web, Workers and Skill together. Existing 0.7.3 through
  0.7.5 waits can continue over the read-only watch interface.

## 0.7.5

- Show estimated capacity after releasing a verified GPU hold in
  `status --json`. With equivalent immediate fit and queue demand, automatic
  host selection prefers holds the job can actually use. The Worker account
  shares them across chats.
- Update the CLI, Worker and Skill together. Active 0.7.3 and 0.7.4 waits
  can continue through the read-only `watch` RPC.
- Use `followup show --receipt-only` to check status without claiming an
  event. Errors for damaged records in `followup show` and `followup list`
  omit the record's contents.
- Use `watch` to observe selected jobs across temporary disconnects. Both
  `wait` and `watch` mark stale rows when a deadline interrupts a query.

## 0.7.4

- Default Agent examples to a single unlimited wait. Register one durable
  follow-up from accepted batch or run IDs and check `armed` on return.
  Existing 0.7.3 waits can continue through the read-only `watch` RPC.
- Show a bounded failure category, evidence code and next action in job
  details. Reuse the progress log read and keep console text out of alerts.
- Track per-job observed peak MiB, sample count and longest gap on each
  allocated GPU using existing process group samples.
- Surface the submitted `metadata.revision` as `code_revision` in job,
  batch and recap summaries.

## 0.7.3

- Shorten Follow-up chat delivery to status counts and an ACK command. The
  first receipt returns the action and key outcomes. Saved context and all
  original members remain available through `followup show EVENT_ID`.
- Add temporary GPU holds to the Web overview. Reserve the next run's
  expected memory on an idle GPU or after a managed job finishes. Release
  early, hand off automatically when a job is assigned, or let the helper
  expire after at most 30 minutes.

## 0.7.2

- Recognize the outer Orca chat for Follow-up registration and receipts.
  The Mac needs a configured `orca-chat` adapter. Missing configuration
  blocks automatic registration in Orca. Existing registrations and the
  Worker protocol remain unchanged.
- Shorten interim `wait` results, including timeout and early failure. Each
  job keeps its identity, status, terminal exit code and actionable warnings.
  Use `--full` for all details during a partial wait.
- Record sampled queue blockers without changing job records or eligibility.
  Inspect a run with `job`, the observed totals with `recap`, and per-run
  evidence with `recap --full`. Historical wait reasons cannot be reconstructed.
- Show the latest valid `GPUOPS_PROGRESS` report in job details, including
  after failure. Only a running phase with sufficient evidence gets an ETA.

## 0.7.1

- Route `job`, `logs` and `cancel` directly to the saved server when it
  matches the current configuration. An offline peer no longer delays
  these calls. Unconfirmed cancellations require an explicit destination.
- Fetch the active queue and first 100 recent results in one `recap`
  request per server. Preserve other hosts and completed pages on failure.
- Index pending submissions and idle follow-ups locally. Avoid repeated
  metadata lookups when accounting for Worker storage.
- Recommend waiting for temporary GPU memory pressure. Suggest changing
  resources only when the measured total capacity rules out a fit. Keep
  scheduling and memory reservations unchanged.
- Retain the first cancellation request time and optional reason through
  Worker restarts, job details, batch outcomes, completion messages and recap.
  Ordinary records omit both fields. Once a new cancellation has been saved,
  older releases may reject those records. Update the controller, Web service
  and Workers together.
- Guide Agents through staged cross-server batches, long waits under client
  limits, final checks after early failures and separate result paths on reruns.

## 0.7.0 — CLI v2

- Default to compact JSON summaries. Use `--full` on supported commands
  to request the prior detail level. Consumers of nested job records or
  process details should detect `gpuops.cli/v2` via `version --json`.
- Return ten entries by default for history, batch listings and follow-up
  listings. Page recap details separately from whole-window totals.
  JSON log tails default to 4 KiB. Explicit byte limits take precedence.
- Send one trigger outcome per per-job chat message. Keep decision flags,
  result warnings and recovery information, with full records still available.
  The Worker RPC, Web interface, adapter envelope and stored state are unchanged.

## 0.7.0 — Development build

- Save complete batch plans before the first submission. List, inspect, resume
  or wait for a batch by ID from another chat on the same controller.
- Check declared result paths on the server and report when the file was
  changed again after a run ended. Show activity, checkpoint waits and
  possible stalls without sending alerts or changing the job.
- Review projects with `gpuops recap` and the Web console. Report both job
  GPU-hours and time with overlapping jobs on a card counted once. Preserve
  batch notes, follow-up conclusions and pending decisions.
- Update the controller, Workers and local checker together. The local checker
  now reads observation details and decision flags on follow-up records.

### Included work from the 0.6.0 development build

- Upgrade the control client, Workers and Agent skill together. A 0.5 Worker
  cannot read a queue with an `output_disk` request or a `console_incomplete`
  flag, even when the job has finished. Already running jobs keep their old
  supervisor.
- Check [output disk space](docs/CHECKPOINTS.md) at submission and before GPU
  allocation. Report persistent shortages for running jobs via Mac alerts.
  Bundle a single-file checkpoint helper that keeps the previous save and
  retries the same step after a space or quota failure.
- Keep running experiments alive when the console filesystem fills. Retry
  final records with the original outcome and let Worker heartbeats recover.
  Retry launches after space returns. Enabled Worker alerts warn below
  512 MiB free on the state volume and reset at 1 GiB.
- Submit multiple manifests in order with progress on stderr and a compact
  result per file. Report local journal creation failures as unsent.
  Fresh jobs skip the preliminary remote lookup. Recovery still uses the
  original server and run ID.
- Wait for a batch with `gpuops wait RUN_ID ... --json`. This process returns
  the outcomes without sending a message. Look up existing registrations
  with `followup list --run-id RUN_ID --json`. The checker skips delivery
  work for inactive events.
- Use one completion mechanism per comparison. A native Agent wait or
  trigger takes precedence. Otherwise use `followup register` for one job
  or a group. This replaces `followup add`. New waiting jobs live in groups.
  Existing event history remains readable. Resolve any old standalone
  `waiting` registrations before upgrading. Background status counts queued
  messages awaiting acknowledgement separately.
- Package a fleet deployment once. Retire the old symlink installer, the
  0.3 protocol workaround and the one-time 0.4 migration tools. The original
  [restore procedure](docs/VALIDATION.md#archived-040-cutover) remains available.

## 0.5.0 — Unreleased

- Show managed log estimates in the active queue without requiring a visit to
  each job. Reuse GPU overview samples matched by server and launch receipt.
  Repeated progress counts keep the previous timing baseline. When a log ETA
  is unavailable, show a valid submission estimate with the phase progress.

- Allow jobs to share a GPU with `resources.exclusive: false`. The Worker
  reserves each job's per-card `memory_mib`, accounts for external usage, and
  defaults to two managed jobs per GPU. Status, queue, and job queries show
  the allocations and per-job requests.
- Upgrade the controller and Workers together. Version 0.5 reads existing 0.4
  records. Version 0.4 rejects records containing `exclusive: false` or the
  new launch fields `start_ticks` and `boot_id`. An exclusive job started on
  0.5 can therefore block rollback to 0.4 even after the job finishes.
- Show each card's GPUOps jobs, their mode and request, and the remaining
  shared budget in the Web console, along with per-process GPU memory and the
  other jobs on a selected job's cards. Read a selected job from its own
  server instead of searching every server, and cache the active queue for 15
  seconds like GPU samples; manual refresh and cancellation bypass the cache.
  Unchanged polls no longer redraw the page, and logs keep their scroll position.
- Restyle the Web console: one header bar, separate server cards, utilization
  and memory bars, dot status indicators, compact mobile GPU cards, and a dark
  theme that follows the system. Explanations move into tooltips.
- With no configured target, `queue`, `history`, `fleet`, and `deploy` now exit 1
  and report `no_servers_registered` instead of returning success with empty
  results. Scripts that need to check for an empty registry can use
  `gpuops server list --json`. Direct deployment via `--ssh-alias` still works.

## 0.4.0 — Unreleased

- Sample each GPU every five seconds as designed (it had slipped to ten) with
  sampling children that import only the standard library, and check CUDA just
  before leasing instead of on every idle sample. An idle 8-GPU server spends
  roughly a quarter of the previous CPU on sampling.
- Remove the queue event log that nothing read, skip storage scans below the
  cleanup watermark, skip fsync for heartbeat and GPU sample files, and drop
  the extra health call before each submission.
- Fix `reconcile` on an installed server or a controller with no registered
  servers. Use one GPU reservation rule, including UUIDs and expired leases, for
  scheduling, job explanations, and automatic host selection.
- Stop Web console polling while its tab is hidden and turn off its access log.

- Resume original Claude Code Desktop and Antigravity chats through the shared
  checker. Infer desktop/session identity during registration and receipt;
  return `first_receipt` to distinguish new work from a duplicate message.
  See [tested desktop boundaries](docs/FOLLOWUPS.md).

- Require one published release across controllers, server CLIs and running
  Workers. Report a version mismatch instead of probing optional features or
  retrying older RPC variants; `server add` upgrades a different installed release.
- Return and persist complete execution-result fields. Remove the unused
  host-wide GPU probe and migration sampling barrier; launches require GPU UUIDs.
- Replace hidden host arguments with `submit --server` and `deploy --ssh-alias`;
  remove `queue --all`, and report `doctor.telemetry_ok`. Remove the `--host`
  aliases: use `--server` for `job`, `logs` and `cancel`, and `web --bind`.
- Add `deploy install --no-start` to install a release while keeping the Worker
  stopped, as used by the 0.4 upgrade.

- Remove the unused `tracking` field from `gpuops/v1` manifests. The [0.4
  upgrade](docs/VALIDATION.md#archived-040-cutover) converts saved records and fills in explicit
  result fields and single-job follow-up outcomes.

- Add lightweight `watch` batches and share one on-demand macOS checker between
  Worker alerts and follow-ups. Expose independent switches and last-round
  statistics; network delivery no longer holds the follow-up record lock.

- Add optional email to macOS Worker stop/recovery alerts. Reuse an SMTP settings
  file with `gpuops alerts enable --email-config`; desktop and email delivery
  retry independently. No changes to experiment manifests or remote Workers.

## 0.3.0 — 2026-11-07

- Add optional server-side completion email for succeeded, failed, and cancelled
  jobs. Configure SMTP once with `gpuops notify`; experiment manifests stay the
  same. Sending runs outside the scheduling loop and retries from saved progress.
- Start notifications from first enable, skipping older history; preserve delivery
  progress across Worker restarts. SMTP acceptance does not guarantee inbox delivery.
- Include notification setup with the installed Agent guides and test the command
  from independently installed packages.
- Include the macOS Worker stopped/recovered desktop alerts added after 0.2.1.

## 0.2.1 — 2026-10-23

- Fix history table project cells losing table layout on desktop, which shifted
  their text and row borders. Preserve long-name truncation and the stacked
  layout on narrow screens.

## 0.2.0 — 2026-10-23

First public release.

- Make first-time installation, SSH-alias registration, and experiment
  submission the primary project workflow.
- Support a control CLI installed from a built wheel, with deployment and
  optional skill resources available outside a source checkout.
- Separate server registration from optional Codex skill installation.
- Document the terminal-Agent CLI contract and expose machine-readable version
  information.
- Return observed process exit codes and launch errors as structured task results,
  preserving the RPC v1 job shape for older clients. Unknown historical results
  remain null. Persisted terminal results require a compatible Worker on rollback.
- Test installed clients outside the checkout with both pip and uv, including
  source-archive deployment and optional skill installation.
- Isolate Worker environments from system Python packages, fixing source
  installation on hosts whose system `packaging` predates SPDX license support.
  Exercise source deployment with pip 22.0.2 in Linux CI.
- Keep storage accounting working when a sampling or atomic-update file disappears
  during enumeration, instead of failing an otherwise valid queue operation.
- Use generic server and experiment examples, document the shared Unix-account
  trust boundary, and adopt the MIT License.

## 0.1.0 development baseline

- GPU monitoring from shared Worker samples, independent per-device retries,
  and UUID-bound allocation.
- Durable queued jobs, bounded logs, cancellation, Worker recovery, and
  submission reconciliation.
- Active-job summaries, paginated history, job explanations, and a loopback Web
  console with optional log-based progress estimates.
- Registered SSH servers and server-local access through the installed CLI.

The baseline describes implemented functionality; it is not a claim that a
package was published to PyPI or that every server passed live acceptance.
