# GPUOps

[English](README.md) | [简体中文](README.zh-CN.md)

GPUOps monitors Linux NVIDIA servers and runs experiments through a durable
queue. People and terminal Agents use the same CLI to inspect GPUs, submit work,
read bounded logs, recover uncertain submissions, and cancel managed jobs. An
optional Web console runs on your control machine.

GPUOps uses your existing OpenSSH access. Each server runs one user-level Worker
with no listening port. Accepted work continues while the control machine is
offline. The supported setup is a POSIX control machine and Linux NVIDIA servers;
Windows control machines and non-NVIDIA accelerators are outside this release.

## Install

Use Python 3.10+, OpenSSH (`ssh` and `scp`), Git and
[uv](https://docs.astral.sh/uv/getting-started/installation/) on your control
machine. Version 0.7.9 is in development. Install this checkout with the Web
console to use the features described here.

```bash
git clone https://github.com/OHHHHHHei/GPUOps.git
cd GPUOps
uv tool install '.[web]'
gpuops version --json
```

The standalone command works from any directory. If uv reports that the tool
directory is missing from `PATH`, run `uv tool update-shell` and reopen the
terminal.

For a published version, download its wheel from
[GitHub Releases](https://github.com/OHHHHHHei/GPUOps/releases) and use the
instructions for that release. GPUOps is not published to PyPI. Keep the
controller and Workers on the same build.

For development, run `uv sync --all-extras --frozen` in the repository and
prefix the commands below with `uv run`. See [Contributing](CONTRIBUTING.md).

## Connect a server

Each server needs:

- Linux, an NVIDIA driver, and `nvidia-smi`.
- Python 3.10+ with `venv`.
- An accessible Python dependency source or cache.
- Home-directory quota for GPUOps' 1 GiB owned-data budget.
- An OpenSSH alias that already works for your account.

```bash
ssh gpu-server
```

Then, on the control machine:

```bash
gpuops server add gpu-server --json
gpuops server list --json
gpuops status --json
```

`server add` reuses a ready installation of the same release, starts a stopped
Worker, and installs the local GPUOps package when the server has no installation
or runs a different release. It adds the registry entry after the Worker is
ready. The alias becomes the server ID unless an existing installation already
has an identity; use the returned `server.id` in job manifests.

`status` reports GPU telemetry and `worker.ready` separately. A ready Worker can
accept an explicit-host job while telemetry is unavailable; the queued job waits
for reliable GPU observations before launch.

## Submit an experiment

Prepare the code, runtime environment, and data on your chosen server. Save a
manifest such as `job.json`, replacing the working directory, command, server ID,
and free-memory requirement with your experiment's values:

```json
{
  "api_version": "gpuops/v1",
  "id": "baseline-seed-42",
  "project": "example",
  "command": ["python", "train.py", "--seed", "42"],
  "working_directory": "/srv/experiments/example",
  "resources": {
    "host": "gpu-server",
    "gpu_count": 1,
    "memory_mib": 18000
  }
}
```

```bash
gpuops submit job.json --json
gpuops job RUN_ID --json
gpuops logs RUN_ID --json
gpuops queue --json
gpuops history --json
```

CLI v2 returns compact JSON summaries. Use `next_cursor` for ten-job
`history` pages. Use `--offset` with `next_offset` for `recap`, `batch list`
and `followup list`. Inspect commands and environment with
`gpuops job RUN_ID --full --json`, or process ownership with
`gpuops status --server ID --full --json`. Compact logs hide valid reports before
taking 4 KiB. Use `gpuops logs RUN_ID --full --json` for raw output.
If `truncated` is true and the first error is missing, try `--tail-bytes 16384`.

Save the returned `run_id` and check `submission_state: "accepted"`. Submission
validates the manifest automatically. `gpuops validate job.json --json` is
available when you want to check it without submitting. For supported fields
see `gpuops schema job --json`. Inspect `validation_errors` on rejection.

For a batch, run `gpuops submit baseline.json candidate.json --json`.
The client saves the whole plan first and prints a batch ID to stderr.
Read the final JSON's `batch_id` and `submissions[]` even on exit 1. To
continue from another chat on the same controller, use the saved ID.

```bash
gpuops batch list --json
gpuops batch BATCH_ID --json
gpuops batch BATCH_ID --metrics --json  # compare GPU hours, memory, progress and phase compute
gpuops batch resume BATCH_ID --json  # only to recover incomplete submissions
gpuops wait --batch BATCH_ID --json
gpuops recap --since 24h --json
gpuops recap --since 30d --summary --json
gpuops recap --since all --project NAME --summary --json
```

For a comparison submitted in stages, create a named batch with
`gpuops submit baseline.json --batch comparison-01 --json`. Use that name
on the same controller for the remaining submissions, even across servers.
Every new `submit` adds runs. Recover an interruption with `batch resume`.
Choose one native wait or one registered follow-up for the group.

Use string fields in `metadata` to pass the purpose, variant, seed and an
independent result path for each run. Include `metadata.revision` when you
know the code version. Summaries call this `code_revision`. For example, use
`{"workload":"training","purpose":"Compare loss","variant":"baseline","seed":"7","result_path":"out/base-7.json"}`.
Set `metadata.workload` to `training`, `evaluation`, `inference` or `other`.
In [usage totals](docs/CLI_CONTRACT.md#workload-accounting), check label
coverage before reporting training GPU hours. The project recap plots
deduplicated time and links the three costliest failures. Jobs that emit
[compute records](docs/COMPUTE.md) also show average TFLOP/s and, when
the hardware peak is known, MFU in the job details.

Choose **全部时间** for all retained project history. The recap adds model
FLOPs reported by jobs ending in the period, including failed attempts.
Read [coverage and limitations](docs/CLI_CONTRACT.md#reported-model-flops)
before quoting a total. Older summaries are recovered in the background.

On a rerun, change both the program's output destination and `result_path`.
Changing the working directory leaves an absolute output path unchanged.
In `gpuops job RUN_ID --json`, inspect `explanation.details.failure` for
a failure clue and `memory_peaks` for the observed lower bound on each card.
Check sample counts and gaps before using those values.
The [health and result checks](docs/JOB_HEALTH.md) are read-only. Check file
contents before drawing conclusions. The **项目回顾** Web tab shows jobs,
issues, notes and GPU hours by project. See the [CLI contract](docs/CLI_CONTRACT.md#experiment-batches-and-project-review)
for recovery and resource accounting.

Omit `resources.gpus` for normal use: the Worker chooses eligible physical GPUs
within the requested host and count. Use `gpus` when you require particular
physical indices. By default jobs run exclusively and require `memory_mib` free
per GPU. For sharing, set `"exclusive": false` and request a positive per-GPU
`memory_mib`. The Worker reserves that amount until release and admits up to two
managed jobs per card by default. GPU memory usage is unrestricted at runtime.
For a queued job, check `job RUN_ID --json`. Keep the requested peak on
`wait`. For memory blockers, `adjust_resources` means too few candidate GPUs
can fit that peak even at total capacity. On `inspect_gpu_status` check the
GPU samples and current workloads.

`job` also shows sampled [queue delays](docs/CLI_CONTRACT.md#queue-wait-observations)
under `explanation.details.queue_wait` when recorded. A training program that
emits [structured progress](docs/PROGRESS.md#job-query) can supply
`explanation.details.progress`. Its ETA covers the reported phase only.
After a failure, check the last report before opening the logs.

`host: "auto"` also chooses the server. Use it only when every candidate
is authorized and has the experiment assets prepared. Host selection is frozen
before submission and recovery keeps that destination.

If a submission response is unclear, recover the saved request:

```bash
gpuops reconcile RUN_ID --json
# If the CLI exited before showing a Run ID:
gpuops reconcile --list --json
```

Each new `submit` without `--run-id` creates a distinct experiment. Recover an
uncertain request with `reconcile` to preserve its identity. To cancel managed
work, use `gpuops cancel RUN_ID --reason "superseded" --json` and query until it
reaches a terminal state. The first cancellation time and optional reason
are retained. Keep the reason safe to share in follow-up receipts.

## Protect checkpoints on a data disk

Add the following object inside a job's `resources` to check an existing
remote directory. The example budgets 12 GiB for the next complete save.

```json
{"output_disk": {"directory": "/data/run", "min_free_mib": 12288}}
```

The Worker waits for space before allocating a GPU. Jobs on the same
filesystem share the available space. For protection during a write, copy
[the helper](examples/checkpoint.example.py) to the training project as
`checkpoint_saving.py` and change the save call.

```python
from checkpoint_saving import save_checkpoint

save_checkpoint("/data/run/latest.pt", lambda f: torch.save(state, f))
```

The helper keeps the previous file until the replacement is complete. A full
disk or exhausted quota makes the training process wait at the same step.
It keeps its GPU. See [the guide](docs/CHECKPOINTS.md) for timeouts, sizing
and multi-GPU training.

## Use any terminal Agent

Any Agent that can invoke a terminal and parse JSON can use GPUOps. Give it the
[Agent guide](docs/AGENT_GUIDE.md) and [CLI contract](docs/CLI_CONTRACT.md). There
is no required Agent vendor, SDK, or MCP server.

Codex users can optionally install the bundled skill on the current machine, or
under the SSH account of a registered server:

```bash
gpuops skill install --json
gpuops skill install --server gpu-server --json
```

The destination is `~/.codex/skills/gpu-infra`, or `$CODEX_HOME/skills/gpu-infra`
when `CODEX_HOME` is set in that account. Agents running as the Worker's Unix
account on a server can call `~/.local/bin/gpuops` from any experiment directory
without a source checkout or an SSH connection back to that server.

## Open the Web console

```bash
gpuops web
```

Open `http://127.0.0.1:8787`. The console shows physical GPU indices, process
ownership and GPU memory, each card's GPUOps jobs and shared budget, active jobs,
paginated history, job explanations, and bounded logs.
`gpuops web --demo` shows deterministic example data. The server accepts
loopback binds only. Use a trusted tunnel for remote access.

**GPU 总览** lists managed experiments across hosts above the hardware tables.
Click a GPU index to locate its card or a job name to open the details. Each
multi-GPU run appears once. Jobs on the same card have separate rows. A phase
ETA covers only that phase.

With [compute reports](docs/COMPUTE.md), compare the phase average to recent
TFLOP/s and MFU. Recent throughput uses two to five minutes of continuous
reports. A drop of at least 30% from the preceding window appears on the page.
Throughput covers all assigned cards together. Even for shared jobs, MFU uses
the full peak of each allocated card.

In **项目回顾**, choose a time window and project. Search jobs, batches, purpose
or code revisions, or show only jobs needing attention. Search applies to the
whole list, including collapsed batches. Totals still describe the selected
project and window. Complete recaps can be reused for 60 seconds. In **历史**,
returning to a page reuses it during the current visit. Use **立即刷新** to
request current data. For GPU hours alone, `gpuops recap --since 30d --summary --json`
skips result file checks.

For a brief gap between runs, use **占卡** on an idle GPU or **结束后占卡**
on a GPU with one running job managed by this Worker. Enter the next run's
memory in GiB per card and a duration of 1–30 minutes (default 30). The timer
starts when the CUDA helper starts. Allow some headroom for its context.
Only **占卡中** confirms the allocation. The Worker releases it before starting
the next job assigned to that card. Release it manually before a direct launch.
For GPUOps jobs, submit the full memory request. `gpuops status --json`
shows [verified handoff capacity](docs/CLI_CONTRACT.md#temporary-holds-and-automatic-placement).
When hosts fit the whole job and have equal queue demand, `auto` favors
reusing holds. Any chat on this Worker account can use them.
Use this only where permitted. See [handoff limits](docs/REMOTE_WORKER.md#temporary-gpu-holds).

Running jobs can show a training or phase ETA in the queue before you open
their details. The queue reuses the GPU overview's log samples when it can
match a process to the job. If logs cannot predict an end time, the dashboard
shows a labeled estimate from the start time and `schedule.expected_duration`
while it is still in the future. Otherwise the ETA is unknown. Phase progress
remains visible when available. For new training code, use the
[structured progress emitter](docs/PROGRESS.md).

## Get email when a job finishes

Configure SMTP once per server to receive email when a managed job succeeds,
fails, or is cancelled. The Worker sends the email, so your control machine can
be offline. Existing job manifests need no changes.

```bash
gpuops notify configure smtp.json --server gpu-server --json
gpuops notify test --server gpu-server --json
```

See [Job completion email](docs/NOTIFICATIONS.md) for the SMTP settings and how
to check status or disable email.

For a job whose only human email should be the later follow-up analysis, submit
it with `gpuops submit job.json --email off --json`, then select
`analysis_complete` in the follow-up registration.

## Return to the original chat (experimental)

For a single view of selected jobs and their assigned GPUs, run
`gpuops watch baseline-01 candidate-01 --json`. Add
[`--until-change`](docs/CLI_CONTRACT.md#observe-selected-jobs) if the next
status transition matters. Use `wait` for final results.

If an Agent will wait in the current turn or resume the chat with its own
background task or trigger, skip registration. Otherwise register one group
per comparison and leave waiting to GPUOps.

If the client resumes the chat when a background command exits, run one
command for the whole comparison using the IDs returned by `submit`.
Omit `--timeout` to wait until all jobs finish. A client can still stop
the command. Use a durable trigger or Follow-up if that could interrupt the wait.

```bash
gpuops wait baseline-01 candidate-01 --json
```

This process waits for all jobs. On timeout (exit 124), continue with the
original IDs. If `--fail-fast` returns early on a failure or cancellation,
inspect it and wait again for the original IDs without the flag. If you
continue with `pending_run_ids` alone, refresh the full set before reporting.
Interrupting the command leaves the jobs running. Until the group finishes,
`wait` keeps status and warnings and skips routine experiment metadata.
Use `--full` for interim details.
When taking over, check `gpuops followup list --run-id baseline-01 --json`
and any existing native trigger first.

When registered experiments finish, GPUOps can return to the original
Codex Desktop, Claude Code Desktop, Antigravity or [Orca chat](docs/FOLLOWUPS.md#orca-chats).
The original chat reads the saved results and reports the requested analysis.
Orca uses the outer session ID and a configured `orca-chat` adapter.

From the original chat on macOS, register one batch with
`gpuops followup register --batch BATCH_ID --json` or give each run ID to
`gpuops followup register --run-id A --run-id B --json`. Add `--action TEXT`
for custom instructions. With `armed: true`, leave the checker to wait.
Check event state and any `background_error` if false.

For email, extra context or separate messages, edit
[`examples/followup.example.json`](examples/followup.example.json) and run

```bash
gpuops followup register examples/followup.example.json --json
```

GPUOps detects the client and session, so the file needs no `target`. Jobs may
span servers. `per_job` emits one event as each member succeeds, fails, or is
cancelled; `all_terminal` waits for every member and emits one grouped event.
Chat continuation and human email (`none`, `terminal`, or `analysis_complete`)
are chosen independently. The registering Agent supplies the action and context;
The chat receives status counts and an ACK command. The first ACK supplies
the task. Use `gpuops followup show EVENT_ID --json` for context and full membership.

For a single job, give `register` a one-member group. See [follow-ups](docs/FOLLOWUPS.md) for tested client versions,
receive/complete ACKs, email setup, and external adapters.

## Get Worker alerts on macOS

Enabled alerts also warn when the Worker state filesystem has less than
512 MiB free. The warning resets at 1 GiB. During disk pressure the
supervisor keeps draining the child's output and retries final records.
Check `job.console_incomplete` for gaps in console capture. Alerts also cover
inaccessible output directories and persistent low space on declared data disks.

Get a desktop notification when a Worker stops and another when it is ready
again:

```bash
gpuops alerts enable
gpuops alerts test
```

If SSH fails, the status is reported as unknown and no stop notification is
sent. To also receive email, reuse the SMTP file from job completion setup:

```bash
gpuops alerts enable --email-config smtp.json
gpuops alerts test --json
```

Desktop and email delivery are tracked independently, and a failed channel
retries on later checks while the event remains relevant. Use
`gpuops alerts enable --no-email` to return to desktop-only alerts,
`gpuops alerts status --json` to see the latest observations and delivery
errors, and `gpuops alerts disable` to pause both channels. See
[Worker alert email](docs/NOTIFICATIONS.md#worker-alert-email-on-macos) for
details.

## Background checker

Worker alerts and chat follow-ups share one macOS checker. It runs every 60
seconds while either feature has work, batches each server's queries into one
SSH call per round, and unloads when neither needs it. It runs while you are logged in; your Mac must be
awake and able to reach the servers.

`gpuops background status --json` shows which features are enabled and the last
round's SSH calls and errors. `gpuops alerts disable` and
`gpuops followup disable` pause each feature without affecting the other.

## Operating boundary and maintenance

The queue coordinates jobs sharing one trusted Unix account on each server.
External GPU processes block exclusive jobs. Shared jobs account for their
observed usage and can run alongside them if memory is available. The Worker's
leases coordinate jobs in that account. Other users can start programs directly
at any time.
Cancellation only signals identity-verified managed processes.

GPUOps confirms GPU capacity twice before allocation and binds launches to device
UUIDs. Failed devices are retried automatically. GPU telemetry comes from the
Worker's shared samples; repeated queries do not start extra probes.

The Worker needs no Docker, `sudo`, systemd, or server-side HTTP service. It does
not start automatically after a server reboot; use `gpuops fleet start --json`.
Stopping a Worker leaves its experiment supervisors running. GPUOps owns at
most 1 GiB per server for installation, cache, durable state, and bounded logs;
experiment outputs and datasets stay with your project.

The control machine, server CLIs, and running Workers use the same release; a
mismatch returns `version_mismatch`. Update the older side. Run the following
from an updated controller when upgrading a registered server.

```bash
gpuops deploy install --server gpu-server --json
gpuops deploy status --server gpu-server --json
```

To update all registered servers, `gpuops deploy install --json` builds one
package and reports each host separately. Refresh the local Agent instructions
with `gpuops skill install --json` after updating the control client.

Other maintenance commands are `gpuops deploy rollback|uninstall` and
`gpuops fleet start|stop|status`. To disconnect a server after its managed work
has finished, use `gpuops server remove gpu-server --json`; this stops its Worker
and removes the local registration while preserving its installation, records,
and experiment data. It refuses active jobs. See
[Remote Worker](docs/REMOTE_WORKER.md) for deployment and rollback details.

## Documentation and development

- [Agent workflow](docs/AGENT_GUIDE.md) and [CLI compatibility contract](docs/CLI_CONTRACT.md)
- [Architecture](docs/ARCHITECTURE.md) and [Remote Worker operations](docs/REMOTE_WORKER.md)
- [Roadmap and acceptance procedure](docs/ROADMAP.md)
- [Release validation](docs/VALIDATION.md): CI coverage, real-server checks, and limitations
- [Contributing](CONTRIBUTING.md) and [Changelog](CHANGELOG.md)

Run the same checks as CI, then build the wheel:

```bash
uv sync --all-extras --frozen
uv run ruff check .
uv run ruff format --check .
uv run mypy src/
uv run pytest
node --test tests/test_web_polling.cjs
uv build --wheel
```

Browser polling tests require Node.js 22+. Linux process tests use synthetic GPU
observations and do not require physical GPUs. GPUOps is released under the
[MIT License](LICENSE).
