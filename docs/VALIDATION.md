# Release Validation

## 0.7.9 project compute and history recovery

- Compare full, paginated, summary and Web project totals for cross-window,
  shared, multi-GPU, failed and cancelled runs. Include a missing host and
  more than 32 phases. Check adjacent windows and all retained history.
- Confirm report coverage weights whole runs. Exclude unlaunched and active
  jobs. Distinguish absent reports, missing files, gaps and above-peak values.
- Recover historical reports on the report thread with live exits first.
  Check low space, retained rotations, missing logs, interruption and restart.
  Verify an existing summary stays untouched and recap never opens console logs.
- Check a 0.7.8 read-only watch during rollout. Compare Worker and supervisor
  identities, launch times and GPU allocations before and after activation.

## Running experiments in the GPU overview

- Compare a two-card job with its Worker explanation. Check phase ETA, stage
  average throughput, recent throughput and MFU. Keep shared runs separate.
- Exercise a warm ETA sample, a cold start, duplicate reports, irregular
  intervals, a long gap, a changed phase, and a restart with the same name.
  Confirm a sustained 50% slowdown appears even when the phase average hardly moves.
- Open concurrent views, delay one host and disconnect it. Check the other
  host still updates, offline rows retain a timestamp, and a fresh sample
  clears the warning. Count list and watch calls. Check for command, path
  or environment data in the new response.
- Test row links, collapse and expansion, focus, page visibility, narrow
  screens and the demo. Confirm no training or worker restart is needed
  when updating from 0.7.8.

## 0.7.8 agent metrics and diagnostics

- Run `pytest tests/test_agent_replay.py tests/test_compute.py tests/test_progress.py
  tests/test_worker_rpc.py tests/test_worker_runtime.py tests/test_cli.py`.
  Use the eight-run comparison to check one watch per server and the same
  phase totals as individual queries without rereading terminal logs.
- Check rounded segment boundaries, duplicate totals, mixed precision, counter
  conflicts, missing peaks and invalid records. Split a record across rotated
  files. Remove logs and device cache after saving the terminal summary.
  Distinguish a saved empty scan from a missing summary. Restore missing
  models by UUID and compare compact vs. full output for 300 phases.
  Simulate failed writes and verify normal queue completion.
- Compare compact and raw logs for report-heavy output, malformed records,
  a traceback followed by telemetry and a byte limit. Check ETA status,
  result actions and invalid manifest locations. Run
  `node --test tests/test_web_polling.cjs` for display behavior.
- The fixtures use simulated devices and transport. They cannot validate
  the training program's FLOP counts or real storage and SSH latency.

## 0.7.7 long-window history

- Check indexed reads at the exact lower time bound, across equal completion
  times and with a project filter. Exercise a page emptied by corrected
  supervisor exits and a connection lost after a complete page.
- With a fixed clock compare job IDs, device unions, workloads, trend buckets
  and partial results with the previous release. Count remote calls separately
  from local rendering and time the same windows before and after an upgrade.
- Block one result path and verify that later batches still report their
  results. Check that the accounting view does no result probes and retains
  the same GPU hours with overlapping jobs and an offline server.
- In the console, search for a job outside the initially visible batches,
  open its details and go back. Verify history navigation reuses complete
  pages and manual refresh reads from the servers again. Check the desktop
  and narrow layouts in both color schemes.

## 0.7.6 workload and compute reporting

- Compare a shared six-hour union with five hours of training and four hours
  of evaluation. Check clipped windows, midnight, partial pages, offline hosts,
  legacy labels, multi-card failures and corrected supervisor exits.
- Compare `recap --summary` with `--full` on the same data. Verify the summary
  omits job lists, notes and charts. Check project selection in the Web recap.
- Replay rank-duplicated and resumed compute totals. Check shared cards,
  unavailable UUIDs, unsupported peaks, malformed lines and MFU above 100%.
  Exercise ETA and health with the compute line before and after progress.
- Test the bundled emitter without a GPU and verify old read-only waits.
  Use synthetic inputs for integration tests and read-only checks on live jobs.

## 0.7.5 automatic placement on held GPUs

- Run `pytest tests/test_gpu_holds.py tests/test_control.py tests/test_worker_rpc.py`
  with simulated GPUs. Check a two-card hold, a single-card handoff, mixed
  held and idle cards, a competing lease and external memory at the shared
  admission boundary.
- Compare the physical sample with compact status and host inspection.
  Replaced, expired and releasing requests, stale samples and mismatched
  process identities must not provide a capacity estimate.
- Verify that a queued job takes precedence and explicit placement is
  preserved. Exercise read-only watches from 0.7.3 and 0.7.4 clients.

## 0.7.4 completion and job diagnostics

- Exercise a grouped wait with no deadline and both registration shortcuts.
  Verify reuse, opt-in actions, overlap reporting, failed checker loading
  and retry without sending a real message. During upgrade verify 0.7.3
  `watch` and reject mismatched submission and cancellation.
- Test a final traceback and an earlier handled exception. Check for one
  console read, no log text in failure hints and no inference from exit 137.
- Use two shared jobs on reordered GPUs. Check separate process groups,
  verified ancestry, leader identity mismatch, missing
  process memory, duplicate samples, gaps, restart and failed writes. Compare
  terminal job details with the live observations and test Web labels.
- Submit synthetic metadata with a code revision and check job, batch and
  recap summaries independently of the queue's record revision.

## Agent output budget

Run `python -m pytest -q -s tests/test_agent_replay.py` for a deterministic
offline comparison. If `tiktoken` and its local `o200k_base` data are available,
set `GPUOPS_REPLAY_TOKENS=1` to include token counts. Tests use synthetic
RPC replies, a temporary home and a virtual 30-second polling clock.

| Question | CLI invocations | RPC calls | stdout bytes |
| --- | ---: | ---: | ---: |
| First failure, repeated 90-second limits → one unbounded wait | 24 → 1 | 144 → 144 | 15,534 → 722 |
| First start, repeated 110-second limits → watch --until-change | 19 → 1 | 152 → 140 | 12,240 → 594 |
| States and cards for 12 runs on two hosts, job details → one watch | 12 → 1 | 12 → 2 | 5,994 → 1,374 |
| Same 12 active jobs, one queue → one watch | 1 → 1 | 2 → 2 | 2,540 → 1,374 |
| Terminal diagnosis only, periodic job and logs → wait then inspect | 20 → 3 | 20 → 5 | 5,756 → 949 |

Four jobs start together at virtual second 2,070. The 110-second loop
reports the start at 2,090. The first failure happens at 2,130. Staggered
starts may yield multiple changes. Use `queue` when the active set is
sufficient and `watch` to select IDs or include finished jobs. Use `job`
for blockers and diagnostics. Keep live log reads if intermediate steps matter.
These counts measure CLI calls and stdout. A client may batch commands in
one tool call, truncate output or terminate a command before completion.

Measure serialized JSON and completion text separately. Compare the same
snapshot twice, first with the same number of items, then with default page
and log limits. Count tokens locally with a named encoding (for example
`o200k_base`). Keep only aggregate counts. Different tokenizers, commands,
job names and paths change the result.

`tests/test_cli_output.py` uses fixed fixtures and size and content assertions
without a tokenizer dependency. Check that a large command does not enlarge
a receipt, that the per-job chat message stays the same size as group size
grows, and that partial results, failed lookups, exit codes, result reuse
and truncation stay visible. The history and follow-up tests exercise paging
and full-detail retrieval independently.

## 0.7.3 Follow-up notifications

Check the notification and the combined notification plus first ACK separately.
Exercise a single trigger, a mixed group and a hundred jobs. Long actions and
paths must not enlarge the chat notification. Verify the first receipt keeps
the task and exceptions, the duplicate omits the task, and `show` retains
all members and context. Check the adapter envelope and email independently.

## 0.7.3 Temporary GPU holds

Run `tests/test_gpu_holds.py`, `tests/test_hold_child.py` and the Web
polling suite. Use isolated state and a simulated driver. Exercise both
entry points, late occupancy, shared arrivals, duplicate requests, early
release, a closed Worker pipe, timeout and handoff before launch. Verify
that the raw sample retains the allocation while the scheduler can reclaim
only its own holder. Use a dedicated authorized card for any real CUDA test.

## 0.7.2 Waiting, queue delays and progress

- Run `tests/test_cli_output.py` and `tests/test_wait.py`. For a timeout
  or partial failure, verify the original IDs, pending set, observation
  errors, abnormal results, path reuse and exit codes. Compare `--full`
  with the original payload and recheck the final view on completion.
- Run `tests/test_queue_wait.py` with `tests/test_scheduler.py`. Compare
  lease order, GPU indices and CUDA checks with the previous release.
  Inspect recorded seconds across mixed blockers, lost samples, restarts,
  cancellation and launch. Inject a failed write and an observer exception.
  Both must leave the granted lease available to the launcher. Compare
  `recap` and `job` within a window that covers the run's creation.
- Run `tests/test_progress.py`, `tests/test_job_health.py` and
  `node --test tests/test_web_polling.cjs`. Check stale and damaged
  reports, rotated files with identical modification times, counters beyond
  an estimated total, unknown totals, extreme values, phase changes and a failed job
  with a valid last step. A terminal job never shows a progress ETA.
  Confirm that the Worker can import the progress reader without Web extras.
  Bulk status queries should perform no additional log reads.

## 0.7.1 Agent workflow checks

Use the local mocks in `tests/test_batches.py` to submit six runs in stages
under one name on two servers. One fails early, a wait times out and the
remaining five succeed. The last subset exits 0. The complete set still
exits 1 with all six outcomes. Each of the four invocations in the fixture
uses a single query per server, with no new submission or Follow-up.
These counts measure CLI requests. Model wake-ups depend on the host client.

`tests/test_local_access.py` checks that a known run needs one remote
call, including when the destination is offline. `test_recap.py` uses real
Worker indexes and an in-process RPC to exercise paging, project filters
and partial results. `test_control.py` and `test_background.py` verify that
cached lookups skip history and see subsequent writes. When benchmarking
these paths, report the first scan and repeated reads separately. Include
process startup in CLI comparisons and count remote requests independently.

`tests/test_memory_wait.py` checks memory advice with temporary use,
managed reservations, mixed cards, pinned indices and incomplete samples.
Verify that asking for an explanation never changes the queue.
Exercise first cancellation, retries, restart and terminal confirmation in
`test_queue.py` and `test_execution_results.py`. Check that the original
request is still visible in CLI, Web and follow-up receipts. Historical
records and unrelated jobs should have no invented request data.

## 0.7.0 development checks

Local transport tests interrupt six submissions after the fourth remote
acceptance, remove the original manifest and resume twice. The server sees
six unique submissions. They also cover a lost reply after an earlier rejection,
an unreadable plan, invalid batch members and a closed progress stream.

Project review tests cover history pagination, offline hosts, the same run ID
on different hosts, pending decisions and four concurrent shared jobs on one
card. The Web tests check on-demand reads and separate job, health and result
labels. Worker tests use simulated process tables and clocks, real temporary
files and an unresponsive probe. Installed-package checks exercise the result
probe and the bundled Agent documentation.

The real-server trial below predates these features. This version still needs
a separate rollout and observation on representative Linux workloads.

## 0.6.0 development checks

Local tests inject space and quota errors while a child writes through a
real pipe. They cover blocked receipt writes, gaps and recovery in console
capture, release of log reservations, and preservation of the exit result.
Heartbeat and alert tests simulate an outage and recovery. Batch tests use a
simulated transport to lose a receipt and recover only the affected run.
Small disposable HFS+ volumes reproduced failed log preallocation and
interrupted launches. The four queued jobs started once each after space
returned. A separate cancellation released the abandoned reservation.
Installation checks use disposable client and Worker directories.

Output disk tests cover same-device accounting, separate volumes, a missing
directory, degraded heartbeats and notification deduplication. A local test
used the installed wheel and a disposable 48 MiB HFS+ volume. With about
2 MiB free the job waited without a GPU. Freeing space let the simulated
launcher start it once. Filling the volume again interrupted an 8 MiB
PyTorch save. With both serialization formats, the old checkpoint remained
readable while waiting. The helper retried the same step after space returned,
and the reloaded tensor matched the original. Seven simulated Mac checks
during the shortage resulted in one notification to a test receiver.

A two-process CPU Gloo check exercised coordinated retries. Quota errors and
late sync failures use fault injection.

Wait tests cover per-server batching, connection recovery, early return and
timeouts. A local CLI check against the Worker RPC with synthetic job records
confirmed success, failed jobs, timeout, early return and a missing job.
These checks do not establish which clients can wake a conversation when a
background process exits.

### Isolated Linux deployment on 2026-12-26

The 0.6.0 development wheel was transferred over SSH and installed with the
release bootstrap on Linux x86-64, Python 3.10.12. A temporary home, separate
process and mount namespaces, and hidden GPU devices kept the test Worker
apart from the live queue. Fresh installation, Worker readiness, batch
submission, same-ID recovery, waiting on low space and a missing directory,
queue cancellation, skill installation and uninstall passed.

An upgrade from the 0.5.0 build at `5a9b444` preserved one queued job and one
running CPU child with a simulated GPU allocation. The child continued making
progress, retained its launch identity, started once and exited with code 0.
A 12-second `wait` timed out before the next 30-second observation. A repeat
with a 44-second limit observed completion.

On a private 24 MiB Linux tmpfs, the scheduler deferred a job until space
returned. After launch an 8 MiB save hit real `ENOSPC`. The previous file
remained readable. The same process retried the same step once after space
returned and exited successfully. The Linux regression subset passed 341
tests, including the four Linux-only cases. Two PyTorch tests were skipped
in that environment and passed separately on macOS.

Physical GPU execution, NCCL, live desktop and email delivery, real account
quotas, NFS and a production filesystem outage remain unverified for this build.

## 0.5.0 development checks

Queue ETA tests use simulated GPU and SSH observations. They cover two jobs
on one GPU, the same Run ID on different servers, cache expiry, and phase
progress alongside a submission estimate. The queue reads no extra logs.
For deployment validation, the [real-server procedure](ROADMAP.md#remote-acceptance-gate)
covers execution and recovery. GPU sharing can be checked with overlapping
jobs on one card and independent completion or cancellation. The historical
validation below covers earlier builds.

## 0.2.0 validation

GPUOps 0.2.0 has been validated with automated tests and a controlled reinstall
on a shared Linux NVIDIA server. This summary omits private host identities,
usernames, experiment paths, and process records.

## Automated Checks

The CI workflow runs the Python suite and frontend polling tests on Linux with
Python 3.10 and 3.12. Installed-client checks cover Linux 3.10, Linux 3.12, and
macOS 3.12 through both pip and uv.

The distribution checks install clients outside the source checkout through pip
and uv. Each client deploys a Worker source archive; the first also deploys the
built wheel. Both paths verify isolated environments, executable entry points,
and bundled resources. These checks also exercise optional skill installation.
Real venv/pip installation runs here; the Python suite keeps lightweight
deployment state checks. Linux 3.10 additionally tests source
installation using pip 22.0.2. Worker environments do not inherit system Python
packages. These automated tests need no GPU; they use synthetic observations
for scheduling and real local processes for lifecycle checks.

## Controlled Real-server Checks for 0.2.0

A previously installed Worker was uninstalled and reinstalled through its SSH
alias using a wheel-installed client outside the checkout. Historical state was
retained and the server-local CLI worked from an unrelated directory.

A one-GPU manifest with automatic allocation exercised CUDA context creation,
a 1 MiB host/device memory round trip, and cleanup. The CUDA-visible device UUID
matched the Worker assignment. The following checks passed:

- Growing logs and normal completion without a following task.
- Same-Run-ID submission without a second launch, followed by allocation reuse.
- Managed cancellation with SIGTERM, CUDA cleanup, and an observed exit result.
- Child completion while the Worker was stopped; restart collected the original
  result without rerunning the experiment.
- A subsequent CUDA task after recovery.
- Intentional nonzero exit and a structured missing-executable launch error.
- Rollback and restoration between compatible release candidates.

Pre-existing GPU processes retained their process identities. No unrelated
training was cancelled, and the other server's Worker was left unchanged.
No acceptance tasks remained active after the checks.

## Findings Included in 0.2.0

- Isolating Worker virtual environments fixed source builds that accidentally
  imported an older system `packaging` module.
- Storage accounting now tolerates sampling files disappearing between
  enumeration and size reads. Other I/O errors continue to propagate.

## Limits

These checks cover a small CUDA workload on an existing server with retained
history. They do not establish full-memory behavior, training throughput,
server-reboot recovery, or compatibility with every NVIDIA driver. A new host
needs the [remote acceptance procedure](ROADMAP.md#remote-acceptance-gate).

## Archived 0.4.0 cutover

The original [migration and restoration instructions](https://github.com/OHHHHHHei/GPUOps/blob/5a9b444/docs/UPGRADE_0_4.md)
and [migration script](https://github.com/OHHHHHHei/GPUOps/blob/5a9b444/scripts/migrate_to_0_4.py)
remain together in the repository history at `5a9b444`. Use that revision
if an original 0.4 backup ever needs to be read. Current installs use the
normal deployment command.

Development validation on 2026-11-14: the integrated changes passed 797 Python
tests (3 platform skips), 35 Web polling tests, Ruff formatting/lint and mypy.
The installed-distribution smoke passed for the release-baseline changes using
both pip and uv. The migration converted and validated a disposable copy of
476 actual Mac records; re-running changed no files and restoration reproduced
the original bytes. The details and limits of that copy test are recorded in
the archived upgrade guide.
