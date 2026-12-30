# Project Status and Roadmap

GPUOps focuses on monitoring and queued experiments on Linux NVIDIA servers,
controlled from a POSIX machine. Experiment code, environments, data, metrics,
and checkpoints remain in the experiment project. The
[Agent guide](AGENT_GUIDE.md) describes daily use; the
[CLI contract](CLI_CONTRACT.md) defines terminal-Agent integration.

## Release Status

The development branch targets 0.7.8. The [installation guide](../README.md#install)
uses the source checkout until a wheel is published. Find released builds on
[GitHub Releases](https://github.com/OHHHHHHei/GPUOps/releases) and check the
[change log](../CHANGELOG.md) for upgrade constraints.

[Release validation](VALIDATION.md) distinguishes automated checks from
controlled real-server execution. Each new server needs its own acceptance check.

## Existing Capabilities

- Wait for completion without estimating duration, or hand off once by
  batch or run ID. Review a submitted code revision, bounded failure clues,
  and per-card memory samples when available.

- Durable experiment batches with resumable submission and one owner for
  waiting. A project review combines recent history with current jobs, file
  checks, conclusions and decisions even across chats.
- Project reviews show GPU hours by workload, coverage, time trends and
  costly failures. Opt-in [compute reports](COMPUTE.md) supply average
  TFLOP/s and model FLOPs utilization in job details.
- Per-job queue delay estimates by observed blocker, retained after launch.
  Job details include the last valid structured progress report when available.
- [Job health](JOB_HEALTH.md) uses per-job activity to report possible
  stalls without changing job state or sending alerts.

- Shared GPU observations, independent per-device sampling and retries, device
  UUID binding, PCI checks, and CUDA initialization checks before leasing.
- Durable queued submissions, bounded logs, managed cancellation, detached
  supervisors, Worker recovery, and reconciliation of uncertain submissions.
- Registered SSH servers and direct local CLI access on an installed server.
- Active-job summaries, paginated history, project filtering, and explanations
  for waiting or failed work.
- A loopback Web console with independent refresh of GPU, queue, health, and
  optional log-based progress estimates. Running queue rows reuse verified
  managed log samples even when nobody has opened the job details.
- Opt-in, per-card [temporary GPU holds](REMOTE_WORKER.md#temporary-gpu-holds)
  for up to 30 minutes between runs, with handoff to the next eligible job.
- Optional server-side email for succeeded, failed, and cancelled jobs, with
  one-time SMTP configuration and persistent retry progress. The submission
  interface is unchanged; see [notification setup](NOTIFICATIONS.md).

Queue coordination belongs to one trusted Unix account. Exclusive jobs avoid
external compute processes. Shared jobs may run alongside them and account for
their observed memory usage. GPUOps does not enforce isolation across users.
Device retries cannot repair an NVIDIA driver or isolate its shared kernel
locks. ETA remains a planning aid and does not reserve resources.

## Follow-up Work

- Review recorded health transitions against representative runs before
  considering alerts. Check quiet evaluation, shared jobs and waiting for disk.
- Compare project GPU hours with known shared intervals on the next controlled
  server rollout.

- Validate SMTP connectivity and inbox delivery for each deployment after its
  owner configures the mail service. Local tests use simulated SMTP delivery.
- Validate the complete CUDA lifecycle on each new physical server using the
  procedure below. Historical checks on another machine do not transfer.
- Integrate optional structured progress in a controlled training run and compare
  its phase estimate with observed completion and GPU release, including
  validation, checkpoint saving, and early stopping.

## Outside the Current Release

- MCP servers, Kubernetes integration, Windows control machines, and
  non-NVIDIA accelerators.
- OS-level GPU isolation, a multi-tenant authorization service, and control of
  unmanaged processes.
- Code/data/environment synchronization and metric or checkpoint management.
- Guaranteed queued start times, advance reservations, and ETA calibration from
  job history. Existing schedule windows are eligibility checks, not resource
  availability promises.
- Automatic reboot startup and automatic reruns of interrupted experiments.
- A project-specific log-parser plugin framework; the small stdout progress
  protocol and generic log heuristics remain the integration path.

## Remote Acceptance Gate

Use this procedure when changing remote execution or deployment behavior.
Documentation and local Web changes do not require Worker installation or GPU
consumption. Use an authorized test server and experiment.

1. Read `doctor`, `deploy status`, and `status --json`. Record the release,
   Worker readiness, and GPU observations. After deployment, confirm installed
   and Worker releases, fresh readiness, and the reported storage budget through
   the public CLI.
2. For a controlled canary with an explicit host and a one-GPU request, allow
   automatic allocation and verify the assigned physical device against the
   device visible to CUDA. Check live logs, completion without a following
   queued job, same-Run-ID deduplication, and allocation reuse.
3. Check running cancellation and Worker stop/restart recovery while preserving
   unrelated processes. Confirm that stopping the Worker leaves the child
   running and that restart recovers its original result.
4. For deployment changes, check rollback/restoration. Add the date, release,
   run IDs, results, and unverified checks to a private acceptance record.
   Share a redacted summary when contributing validation evidence.

An unavailable GPU or ambiguous result leaves its check unverified. Use public
GPUOps operations rather than editing queue files or bypassing the Worker.
