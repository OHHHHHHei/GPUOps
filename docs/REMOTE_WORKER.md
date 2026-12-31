# Remote Worker Contract

The remote worker is a small process running as the existing SSH user on each
compute server. It opens no network port, needs no elevated privileges, and can
advance accepted jobs while the control machine is offline.

The implementation uses a per-release Python virtual environment that does not
inherit system Python packages. Its dependencies are installed inside that
environment, so older system libraries do not interfere with package builds.
It does not
use Docker, `sudo`, systemd, or a root-owned daemon. GPU Ops also does not install
a reboot-start entry; after a server reboot, the operator must start the worker
again.

The installed `~/.local/bin/gpuops` is also the server-side Agent entry point.
It reads the installation identity from `~/.local/share/gpuops/host.json`, so
the current server remains known independently of the working directory and
Worker lifecycle. For operations targeting that server, the CLI uses the same
fixed JSON RPC locally as the Worker Unix account and does not SSH back to
itself. Use the full path from arbitrary experiment directories unless
`~/.local/bin` is already on `PATH`; deployment does not promise to configure
`PATH`.

## Deployment Boundary

Use live `deploy status`, `fleet status`, and `status` results for installation,
Worker readiness, and GPU telemetry. These are separate observations. [Release validation](VALIDATION.md) summarizes controlled checks; those checks
do not certify a new server or assert current health.

Controllers, server CLIs, and running Workers must use the same published release.
Monitoring uses the deployment's default
state directory. A manually started Worker with a custom `--state-dir` does not
feed fleet monitoring.

The Worker queue belongs to one trusted Unix account. Exclusive jobs avoid
visible external compute processes. Shared jobs may run alongside other users'
processes when enough memory remains after accounting for their observed usage
and the managed jobs' reservations. The Worker never mixes managed exclusive
and shared jobs on one GPU. GPUOps cannot enforce isolation across accounts.

Prerequisites for adding a server:

- working SSH/scp access through a configured OpenSSH alias;
- remote Linux with an installed NVIDIA driver;
- remote Python 3.10 or newer with virtual-environment support;
- a pip-accessible source or cache for GPU Ops dependencies;
- NVIDIA procfs device information and `nvidia-smi` available to the worker;
- enough quota within the 1 GiB GPU Ops budget;
- no unmanaged file at `~/.local/bin/gpuops`, which deployment refuses to
  replace.

For ordinary access, use the installed CLI on the control machine:

```bash
gpuops server add SSH_ALIAS --json
gpuops server list --json
```

`server add` inspects the remote installation, reuses it when it runs the same
release and the Worker is ready, starts a stopped Worker, and installs the local
release when GPUOps is missing or runs a different release. It waits up to 75
seconds for slow startup and creates no new registry entry on failure. Repeating
add for a ready server of the same release does not restart its Worker. An
existing `host.json` keeps its ID; otherwise the SSH alias
supplies the ID. The local registry is `~/.config/gpuops/servers.json` and starts
empty.

Registration does not install an Agent skill. Optionally run
`gpuops skill install --json` on the current machine, or
`gpuops skill install --server ID --json` for a registered server's SSH account.
The default skill destination is `~/.codex/skills/gpu-infra`; `CODEX_HOME` in the
target command environment changes it to `$CODEX_HOME/skills/gpu-infra`. Any
terminal Agent can use the CLI and [Agent guide](AGENT_GUIDE.md) directly.

For lower-level maintenance:

```bash
gpuops doctor --json
gpuops deploy status --json
# Install or upgrade registered targets from the local GPUOps package:
gpuops deploy install --json
```

An installed CLI can deploy without a source checkout: GPUOps packages its
installed Python files and resources as a standard pip-installable source
archive, uploads it, and installs it remotely. Remote dependency installation
still needs an accessible source or cache. GPUOps itself does not need a
published PyPI package. When developing from source, build and deploy an
explicit project root instead:

```bash
uv run gpuops deploy install --project-root . --json
```

To operate on a subset, repeat `--server ID` as needed:

```bash
gpuops deploy install --server gpu-server --json
gpuops deploy status --server gpu-server --json
```

Deployment assigns a fresh random `release_id`, copies the package artifact
with system `scp` to a private upload path, creates the virtual environment at
its release path behind an incomplete marker, installs the artifact, atomically
switches `current`, and starts a Worker. Older release IDs
remain usable as identifiers for rollback and status.
A failed switch attempts to restore the prior release and worker.

For 0.7.9, update the controller, Web process, Workers and bundled Skill
together. Let temporary holds finish before restarting a Worker. During a
rolling upgrade the server accepts the unchanged read-only `watch` request
from 0.7.3 through 0.7.8 clients, including metrics for 0.7.8 only.
Other release mismatches remain errors.
Avoid deploying from the older client.
Existing records without cancellation details remain valid. After the
first cancellation written by 0.7.1, a 0.7.0 reader can reject the job
or a local journal or Follow-up that contains it. Keep the newer release
when such records exist.

The existing GPU sampler records attributed process group memory in
`runs/RUN_ID/memory.json`. This optional file can be read after the job
exits. A failed write does not change the queue or block a GPU allocation.
Upgrades cannot reconstruct earlier samples for ongoing runs.

Queue wait summaries in `queue/waits/` are small, optional files written by
the scheduler. The queue and SQLite index keep their existing formats.
A missing summary only affects diagnosis. Already queued jobs begin accruing
observations at the first new scheduler sample. There is no backfill.

## Required Verification

After installation, do not treat SSH success alone as worker readiness. Run:

```bash
gpuops deploy status --json
gpuops fleet status --json
gpuops status --json
```

For every intended host, verify:

- `installed` is true and `current_release` identifies the intended release;
- `worker_release` matches the active release;
- `worker_ready` or `ready` is true;
- total owned bytes remain below the reported 1 GiB budget;
- the shared GPU snapshot contains the expected devices and process details,
  or reports unavailable/stale telemetry independently of Worker readiness.

The worker is ready only when its stored PID identity matches `/proc`, its
heartbeat status is `running`, its PID and server ID match, and its
timezone-aware heartbeat is not more than five seconds in the future or more
than 75 seconds old. Missing, stale, `starting`, `degraded`, or inconsistent
health fails closed.
The remote submission handler enforces readiness.

The control loop polls independent sampling children without waiting for them.
Each GPU is sampled every five seconds, counted from the previous launch, with a
six-second budget for device checks and PCI-scoped `nvidia-smi` queries. The
sampling children import only the standard library, so each one costs tens of
milliseconds of CPU.
This isolates the sampling processes, but it does not isolate NVIDIA driver
locks. Controlled acceptance observed one targeted device query stalling sibling
queries in the shared NVIDIA driver; process isolation cannot remove that limit.
Heartbeat, cancellation,
and completion reconciliation remain outside those sampling children, but
process isolation alone does not guarantee independent telemetry. Heartbeats
still come only from completed control loops; a stalled control loop takes up
to 75 seconds to become unready. Deployment also allows 75 seconds for graceful
stop and readiness.

Only one query attempt per physical GPU may run at a time. Its PCI-based lock is
inherited by NVIDIA commands, so a query stuck in kernel sleep prevents another
attempt on that card after a Worker restart. Successful attempts are followed by
a five-second interval; ordinary failures back off independently up to 60
seconds. Query timeouts use a separate 60-to-300-second cooldown, measured from
the sampling child's actual exit, so a long kernel stall cannot consume the
cooldown and trigger an immediate repeat. Successful sampling resets both.
Due failed-device retries are spread across control-loop ticks, ordered by their
due time; healthy periodic sampling continues independently.
`status`, `doctor`, the Web overview, job
explanations, and the scheduler read the shared cache without triggering probes.
A missing Worker/cache requires installation or startup; monitoring no longer
falls back to independent queries.

### Automatic GPU Recovery

Every discovered card remains eligible for automatic rechecking. There is no
permanent fault list or manual unblocking step. The old `gpu-quarantine.json`
file is no longer read; archive it when upgrading from the quarantine release.

Each attempt first reads the target PCI device's configuration. A missing or
unreadable device, or an invalid vendor/device identity, fails that card before
any NVIDIA query is issued. A later attempt reads it again, so restoration can
be discovered without invoking a driver that already cannot reach the card.

Just before leasing, the scheduler checks each selected card's CUDA driver
initialization in a bounded child process, with visibility restricted to its
UUID and the returned CUDA UUID verified. This catches readable telemetry with
unusable CUDA initialization. It creates no CUDA context and runs no experiment
or compute workload. A passing card is trusted for five minutes. A failing card
is skipped, so the job takes another eligible card or keeps waiting, and the
card is retried after 60 seconds, doubling up to five minutes. A check that
does not finish in ten seconds is abandoned and never stacked with another one
for the same card. Idle servers with no waiting job run no CUDA checks; the
Worker log records each failed check.

Device failures are shown in the Web console. Failed cards remain unavailable
to the scheduler and retry with the same per-card backoff.
A successful retry clears the current error automatically and resets the normal
sampling interval. A still-running timed-out query retains its lock; automatic
retry never means stacking another query onto it or forcibly resetting a GPU.

A failed or over-budget card cannot be allocated. The scheduler requires two
distinct successful idle observations per selected card, at least two and at most
45 seconds apart, and checks the latest sample's 15-second freshness and the
job's schedule window before leasing. A used pair cannot allocate more work
on a later tick. The Web's last-good display cache never grants allocation.
These changes contain blocked telemetry; they do not repair the NVIDIA driver.

Before unattended use, complete the canary checks in
[ROADMAP.md](ROADMAP.md#remote-acceptance-gate).

## Installation Layout

```text
~/.local/bin/gpuops -> ../share/gpuops/current/venv/bin/gpuops
~/.local/share/gpuops/
  host.json
  deploy.lock
  current -> releases/<release_id>
  releases/<release_id>/venv/
~/.cache/gpuops/uploads/
~/.local/state/gpuops/
  worker.lock
  worker.pid.json
  worker-health.json
  gpu-sample.json
  gpu-sample.lock
  queue/
  runs/
  logs/
```

Files and directories are private to the user. Release switches and state
updates use atomic replacement; deployment and queue mutation use file locks.

## Worker Lifecycle

The host-local commands are:

```text
gpuops worker run --server-id ID [--once] [--interval SECONDS]
gpuops worker start --server-id ID [--interval SECONDS]
gpuops worker stop
gpuops worker status
```

Normal control-machine operation uses `gpuops fleet start|stop|status`, which invokes
those fixed commands over SSH for registered targets. On an installed
server, the unqualified fleet command targets only that server and uses the
local lifecycle implementation; `--server` can select a configured peer over
SSH.

Only one worker loop may hold the worker lock. `start` launches a detached user
process and waits for a fresh heartbeat. `stop` verifies the worker identity and
signals only that PID; it does not signal job supervisors or experiment process
groups. Therefore stopping or upgrading the worker does not terminate an
already-running managed experiment.

The worker is not automatically restarted after a server reboot. Use:

```bash
gpuops fleet start --json
```

## Submission Boundary

The control machine resolves `resources.host = "auto"` across all registered servers. A
server-local Agent considers only its current server by default, and can queue
there even while GPU samples are unavailable. Actual launch still waits for
reliable samples. Multi-host automatic placement needs fresh evidence to choose
a host. Use it only when every candidate is authorized for the experiment and
its code, environment, data, and checkpoints are ready there. An explicit
manifest host is fixed directly and can select a configured peer over SSH;
`submit --server ID` overrides it. In all cases, the chosen host is
written into the manifest and local journal before queue mutation.
Reconciliation searches the journal's frozen destination or destinations even
when they are outside the current default query scope, and does not recalculate
placement.

Submission is idempotent:

- the first request atomically creates the queued record;
- a retry with the same run ID and identical frozen manifest returns that
  record;
- reuse of a run ID with different content is rejected;
- an ambiguous submission result is queried on the same host and run ID, never retried
  on a different host.

Only a successful response containing `durable: true` means the job was
accepted. A pending local journal entry is not proof of remote acceptance; use
`gpuops reconcile --list --json` to inspect pending IDs. `gpuops reconcile
RUN_ID --json` can submit the saved request if it is absent on the server.

The one-shot `gpuops remote --server-id ID` RPC accepts only the versioned fixed
methods `health`, `watch`, `submit`, `list`, `history`, `recap`, `show`, `logs`, and `cancel`. It
reads JSON from stdin, writes one JSON response, and opens no listening socket.
SSH and host-local transports use this same contract.

`recap` takes an ISO timestamp with a time zone in `since` and optional
`project`, `cursor` and boolean `summary`. It includes active jobs on the first
page and seeks the history index by time and project for up to 1,024 terminal
jobs per request. The cursor uses queue completion time even when a supervisor
exit moves every row on a page outside the window. The controller merges by
server and run ID and retains earlier pages if a later request fails.

Full observations check up to 100 distinct result paths per probe, with two
probes at a time. Each has its own three-second deadline. Accounting requests
skip these probes, health history and queue wait files. Both modes check
supervisor exit times and leave commands and environments on the server.

## GPU And Launch Boundary

The worker discovers cards from procfs and validates their index, UUID, and PCI
identity through device-scoped `nvidia-smi`. It marks a GPU idle only when:

- no compute process is reported;
- utilization is within the configured idle threshold;
- used memory is within the calibrated baseline plus tolerance.

The default idle-memory limit is 384 MiB plus 256 MiB tolerance. A process-free
GPU above that limit is treated as residual/non-idle. The scheduler reads two
distinct observations of each selected card, 2–45 seconds apart, with the latest
no more than 15 seconds old. Updating another card never refreshes that evidence.
Exclusive jobs require idle GPUs and the requested free memory on each.
Shared jobs (`resources.exclusive: false`) reserve the requested `memory_mib`
per GPU and may coexist with external processes within the measured budget.
Both modes default to 1 GiB per GPU. Jobs should declare the expected peak.

To configure the managed job limit on a server, write
`{"max_jobs_per_gpu": 2}` to the Worker account's
`~/.config/gpuops/scheduler.json`. The default is 2. The Worker reads this
setting on startup. Lowering it affects subsequent admissions.

After leasing, the worker writes a durable launch intent and starts a detached
per-job supervisor. The supervisor holds a run-specific lock, launches the argv
command with `shell=False`, injects confirmed UUIDs into `CUDA_VISIBLE_DEVICES`, captures bounded
combined stdout/stderr, and atomically writes receipt and result files.
Every allocation persists its UUID mapping, and a launch without one is refused.
Rollback validates queue records with the target release before switching; releases that cannot read these records
are refused. Use an updated client for rollback rather than bypassing that check.

Receipts bind the run ID and launch token to supervisor/child process identity.
Recovery never launches a second child when ownership is ambiguous. A missing,
corrupt, or mismatched receipt fails closed.

## Temporary GPU holds

The local Web console offers one opt-in hold per physical card. The Worker
identifies the card by server, index and UUID. It accepts a request on an idle
card or an instruction tied to the sole running GPUOps job on that card.
Only one trusted Unix account shares this queue. A hold does not belong to a
particular browser or Agent.

- **Immediate.** The Worker considers the request at its next tick, after
  normal scheduling. A queued job that can use the card takes precedence.
- **After a run.** Wait for that run to succeed or fail. Cancellation drops the
  request. If other shared jobs arrive, the original setting stays in effect
  until that run ends. A fresh idle sample is required after completion.
  A busy card or a missed 30-second acquisition window ends the attempt.
- **Allocation.** The helper checks the UUID and queries the card for compute
  processes just before creating a CUDA context. It allocates the requested
  MiB in a single block using the CUDA driver and waits without running kernels.
  The context adds overhead. A failed request is displayed on that card.
  There is no automatic retry or reduction of the requested size.
- **Handoff.** Normal queue ordering, explicit GPU indices, disk checks and
  paired samples still apply. For automatic placement the scheduler prefers
  held cards. It can discount only the live helper's measured process-group
  memory, identified by its PID, boot ID and start time. The dashboard keeps
  the physical measurements. A granted lease releases that helper before the
  training process starts. If the helper cannot exit, the Worker leaves the
  lease to expire. The releasing card stays out of automatic placement and
  new leases until the helper exits, including for shared jobs.
  External processes may use remaining memory or win the
  race before allocation. Direct launches require manual release.
- **Host selection.** The sampler publishes the verified group and projected
  capacity alongside the physical measurements. The collector checks that the
  same request is still holding the same GPU and has not expired. The controller
  checks the latest queue for competing leases. See [placement order](CLI_CONTRACT.md#temporary-holds-and-automatic-placement).
- **Lifetime.** The request lasts 1–30 minutes from helper startup. Repeated
  clicks do not extend it. The server enforces the deadline independently of
  the browser. Release closes the helper's control pipe. Worker exit also
  closes it. An interrupted allocation is never restarted automatically.
  Pending instructions and current status live in `gpu-holds.json` under
  the Worker's state root. Holds create no experiment records or follow-ups.

## Cancellation Boundary

`gpuops cancel RUN_ID` persists an idempotent request.

- Queued and leased jobs become `CANCELLED` without launching.
- Starting and running jobs become `CANCEL_REQUESTED`.
- If a supervisor exits before publishing its first receipt, a starting job
  can be cancelled once the Worker takes the run lock and confirms there is
  no recorded launch, receipt or result. It releases the log reservation.
- The worker verifies the launch token and process identities, then asks the
  supervisor to forward `SIGTERM` to the managed child process group.
- The grace deadline is persisted. After ten seconds, the worker may use
  `SIGKILL`, but only against verified managed process groups.
- The job becomes `CANCELLED` only after those groups are gone.

If identity is incomplete, reused, or inconsistent, cancellation remains
pending or fails. GPU Ops never adopts or kills an unmanaged GPU process.

## Running jobs under disk pressure

With [`resources.output_disk`](CHECKPOINTS.md), the Worker checks the chosen
data volume separately from its own state directory. Jobs awaiting space or
a writable directory stay queued. The Worker adds the requests of leased,
starting, running and cancelling jobs on the same filesystem when admitting
another job. It samples running jobs for the existing Mac alert poller.
Only the training code can retry a checkpoint write that fails mid-save.

When the Worker cannot write the launch intent because the volume or account
is full, the job stays in `starting`. The Worker checks for a previous launch
before retrying on its next tick. If the job is still `leased`, it returns
to the queue on lease expiry.

If the filesystem or account runs out of space after a child starts, the
supervisor keeps reading stdout so training can continue. Output during
the gap may be lost. It retries console capture every five seconds and
records `console_incomplete` with the terminal job. The experiment remains
responsible for saving its own checkpoints and metrics.

If completion records cannot be written, the supervisor retains the exit
code and finish time in memory and retries while holding its run lock.
The allocation can remain occupied until space is restored. A host reboot
or killing the supervisor before the result is saved can lose that result.
A running Worker retries its heartbeat on the next tick. The last visible
heartbeat can become stale during a prolonged outage. Free space first.
Cancellation also needs to persist a request and can fail until space returns.

This protection applies to supervisors launched by 0.6 and later. Existing
0.5 supervisors stay in charge of their jobs across an upgrade. Queue files
omit unused output disk fields and include `console_incomplete` only when
output was lost. A 0.5 Worker restored after a failed install cannot read a
queue containing either new feature, even for a finished job. Upgrade the
fleet before submitting jobs with `output_disk`.

## Storage Budget

GPU Ops may own at most 1 GiB on each host across:

```text
~/.local/share/gpuops
~/.local/state/gpuops
~/.cache/gpuops
```

The partition is 768 MiB for mutable state and 256 MiB for installation plus
cache, with a 128 MiB share-directory cap. State includes a 640 MiB log budget.
Each managed console log is bounded and rotated; worker logs rotate as well.
Cleanup may remove old GPU Ops logs, but not queue records,
receipts, active log reservations, or experiment-owned files.

If the budget cannot fit a deployment, durable record, or log reservation, that
operation fails closed. Already-running supervisors are not stopped to reclaim
space.

Experiment working directories, datasets, checkpoints, and application logs are
outside the budget and outside GPU Ops cleanup ownership. GPU Ops does not
synchronize these assets or the experiment code and environment; the submitting
Agent must prepare them on the chosen server.

## Rollback And Uninstall

```bash
gpuops deploy rollback --json
gpuops deploy uninstall --json
```

Rollback switches to the retained previous release and verifies that its worker
becomes ready. Uninstall stops the worker and removes only managed release/cache
files, the expected symlink, and `host.json`. It refuses to proceed while a
deployment upload or managed job supervisor is still active, and it does not
delete the durable state directory or experiment data.

`gpuops server remove ID --json` is a separate local disconnect operation. It
refuses removal while any active managed job remains, then stops the Worker and
removes the local registry entry. It retains the remote installation, job
history, queue records, and experiment assets. It does not drain the queue or
wait for running jobs to finish; inspect `queue --server ID` and complete or
cancel the work before removing the server.

### Batch observation for the Mac background service

`watch` accepts `{"run_ids": [...]}` with up to 500 IDs. An empty list observes
only the Worker. It checks the Worker process and heartbeat once, then reads
those task files directly, without GPU sampling, queue enumeration or storage
usage scans. A stopped Worker still permits reading saved task records.

The response contains `server_id`, `worker` (process, ready, reason, release,
error_code, heartbeat_at, last_tick_error), and `jobs` keyed by run ID. Every
found task is a complete JobRecord. Missing tasks are null; an unreadable task
has an item-level `error` with code `job_read_failed`, leaving other results
available. Invalid IDs or more than 500 IDs reject the whole request.

`SshWorkerTransport.watch(target, run_ids)` makes one SSH request per batch.
The caller splits larger lists. There is no fallback to individual `show`
requests or `health`; all installations use the same published release.
