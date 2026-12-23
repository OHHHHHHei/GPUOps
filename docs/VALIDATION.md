# Release Validation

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
For the 0.4 cutover, restore the original records before selecting an older
Worker. Follow the [upgrade and restoration procedure](UPGRADE_0_4.md).

## 0.4.0 coordinated cutover

The source changes require a coordinated migration before deployment to existing
installations. Local tests and PR CI are development checks; they do not establish
that the live Mac or servers have been upgraded. Record real cutover acceptance
separately, including restored-history reads and notification/session delivery.

Development validation on 2026-11-14: the integrated changes passed 797 Python
tests (3 platform skips), 35 Web polling tests, Ruff formatting/lint and mypy.
The installed-distribution smoke passed for the release-baseline changes using
both pip and uv. The migration converted and validated a disposable copy of
476 actual Mac records; re-running changed no files and restoration reproduced
the original bytes. The details and limits of that copy test are recorded in
[the upgrade guide](UPGRADE_0_4.md#mac-data-copy-validation).
