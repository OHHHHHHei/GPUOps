# Compute Reports

A training program can report how many model FLOPs it has completed. GPUOps then
shows the job's FLOP/s and its model FLOPs utilization (MFU). GPUOps cannot
measure FLOPs itself, so jobs that do not report have neither value. Reports are
optional and never affect scheduling, progress, ETA or health.

## Record Format

Rank 0 writes one complete line per report to normal stdout.

```text
GPUOPS_COMPUTE {"phase":"training","flops":3.1e+18,"elapsed_seconds":86400.0,"timestamp":1789952400.2,"precision":"bf16"}
```

The prefix is exactly `GPUOPS_COMPUTE ` (including the trailing space). The rest
of the line is one JSON object with exactly these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `phase` | string | Name of the current phase, 1-80 characters. |
| `flops` | finite nonnegative number | Useful model FLOPs that **all ranks together** completed since `elapsed_seconds` was zero. |
| `elapsed_seconds` | finite nonnegative number | `time.monotonic() - phase_start` in this process. |
| `timestamp` | finite number | `time.time()` at emission, as Unix seconds. |
| `precision` | string | Format of the main matrix multiplications: `fp32`, `tf32`, `fp16` or `bf16`. |

This is a separate line because `GPUOPS_PROGRESS` accepts no extra fields. Use
the copyable, standard-library-only [example emitter](../examples/compute.example.py):

```python
compute = ComputeEmitter("training", "bf16")  # When the training phase starts.
for step, batch in enumerate(loader, 1):
    train_step(batch)
    compute.add(world_size * flops_per_rank_step)
    if rank == 0 and report_due():
        compute.emit()
        progress.emit("training", step, total_steps)
```

- Report about every 10–30 seconds and once at the end of each measurement.
  Give each distinct phase a stable name. GPUOps normalizes precision names to
  lower case and accepts `bfloat16`, `float16` and `float32` as aliases.
  Only use `tf32` when that format is enabled.
- **Totals cover every rank.** Multiply by the world size when ranks do equal
  work, otherwise sum the counts across ranks. Identical reports count once.
  Reporting different per-rank counters on separate lines gives invalid totals.
- Count each operation in just one phase and precision. Avoid reporting both
  a parent total and its parts. A change of precision starts a new counter.
- **Start both totals at zero after a resume.** Never restore `flops` or
  `elapsed_seconds` from a checkpoint, and do not derive `flops` from a restored
  `GPUOPS_PROGRESS` counter. Either would claim work this run did not do.

## Counting FLOPs

Count the operations that the model's forward and backward passes require, as in
the MFU definition of the [PaLM paper](https://arxiv.org/abs/2204.02311),
section 4.1.

- Count a multiply and an add as two FLOPs. A tool that reports MACs needs a
  factor of two.
- Leave out activation recomputation, validation and work whose result is
  discarded.
- With frozen layers or adapters, count only the backward work that still runs.

PyTorch's `torch.utils.flop_counter.FlopCounterMode` uses the two-FLOP
convention. Measure one representative forward and backward step before training
starts, with activation checkpointing off because it also counts recomputation.
Operators without a registered formula count as zero. Checked with PyTorch 2.14.

When batch shapes vary, add each batch's own count instead of a fixed value.

`tf32` and `fp32` are different. PyTorch does not use TF32 for matrix
multiplication unless it is enabled, for example with
`torch.set_float32_matmul_precision("high")`.

## Job Query

`gpuops job RUN_ID --server ID --json` returns the result under
`explanation.details.compute`. The following excerpt shows the latest interval.

```json
{"phase":"training","observed_at":"2026-09-21T01:00:00.200000+00:00","elapsed_seconds":86400.0,"flops":3.1e18,"precision":"bf16","gpu_count":2,"tflops_per_second":35.88,"tflops_per_second_per_gpu":17.94,"gpu_models":["NVIDIA GeForce RTX 3090"],"peak_tflops":142.0,"mfu_percent":25.27}
```

| Field | Meaning |
| --- | --- |
| `phase`, `precision`, `flops` | Phase, normalized precision and useful work in the latest interval. |
| `observed_at` | The report's own `timestamp`, not the time of the query. |
| `elapsed_seconds` | Time the average covers. It can be shorter than the job. |
| `gpu_count` | Cards allocated to the job, including any the program left idle. |
| `tflops_per_second` | `flops / elapsed_seconds / 1e12` across all allocated cards, averaged over the reported phase interval. |
| `tflops_per_second_per_gpu` | The same value divided by `gpu_count`. Individual cards are not measured. |
| `gpu_models` | Distinct models of the allocated cards. |
| `peak_tflops` | Sum of the theoretical peaks of all allocated cards at this precision. |
| `mfu_percent` | `tflops_per_second / peak_tflops * 100`. |
| `allows_sharing` | `true` when the job allows other jobs on its cards. Otherwise omitted. |
| `phases` | One row per phase and precision, with segment count, cumulative FLOPs, duration, rates and available peak estimates. |
| `issue` | Why a value is missing or doubtful. Otherwise omitted. |

`compute` is omitted when the log has no `GPUOPS_COMPUTE` line. Treat that as
not reported, never as zero. FLOP/s is not estimated from GPU utilization.

| `issue` | Meaning |
| --- | --- |
| `invalid_record` | No valid record for this run. Check `issue_detail`, for example `elapsed_exceeds_job_age` when elapsed time exceeds the job age by more than 60 s. |
| `no_work_reported` | `flops` or `elapsed_seconds` is still zero. No rate is returned. |
| `gpu_unknown` | The latest sample does not name every allocated card. FLOP/s is returned without MFU. |
| `peak_unknown` | Check `issue_detail` for `unknown_model` or `unknown_precision`. FLOP/s is returned without MFU. |
| `above_peak` | MFU exceeds the published theoretical peak. Check the FLOP count, its unit and the precision. The value is not capped. |

A damaged final record does not hide an earlier valid one. Top-level fields
describe the last valid interval with work, even just after a counter reset.
`rejected_records` and `last_rejection` explain invalid reports without
echoing raw log content.

### Comparing phases

Read `compute.phases[]` to compare repeated training or evaluation intervals.
For each phase and precision, GPUOps estimates the start as
`timestamp - elapsed_seconds`. An interval starting at or after the previous
report ends starts a new segment. To allow for rounded clocks, the boundary
tolerates up to one second of overlap and always less than half the shorter interval.
Otherwise a growing counter replaces the previous reading. A wall-clock jump
can look like a reset, so emit unrounded timestamps and use a stable clock.
Conflicting or out-of-order counters make the totals
uncertain. A phase row sums accepted segments and divides total work by
total reported time. For three separate training passes of 10 TFLOPs each,
the row has `segments: 3` and `flops: 3e13`. Different phases can overlap.
Do not add their durations or MFUs, or add the latest interval again.

Check `possibly_incomplete` when quoting a total. A rejected record, conflicting
counter, console gap, bounded read or oldest rotation can hide work. An emitter
that misses a phase entirely leaves no evidence of that phase.

### Retention and batch queries

- Running jobs use the last 1 MiB of the managed console. After exit the Worker
  reads up to three retained 4 MiB files in the background. It saves structured
  progress and compute values, including known device models, under
  `runs/<run_id>/metrics.json`. Training and queue transitions do not wait for
  this summary. A write failure does not change the outcome.
- `job` prefers that summary and can reconstruct a missing one from retained
  output. `batch ID --metrics --json` returns phase rows in
  `jobs[].metrics.compute.phases` without rescanning completed runs.
  `report_status: none` confirms that a scan found no usable reports.
  `not_saved` means the summary is missing. Use `job` for an individual older
  run. A reconstruction spanning rotated logs is flagged as possibly
  incomplete. Previously deleted files can be impossible to detect.
  `partial` or `unavailable` gives the reason for limited log evidence.
- Compact job and batch output includes up to 32 phase rows per run, ordered
  by last report time. If `omitted_phases` is present, use `--full` to include
  the earlier rows. The stored summary retains every phase.
- On Worker startup, a background pass recovers missing terminal summaries
  from retained logs, newest first. It skips existing files and jobs without
  output. A retained rotation during recovery signals possible earlier loss.
  New exits have priority. Recovery pauses under low disk space and a restart
  can resume missing work. Deleted output cannot be reconstructed.
- [Project recaps](CLI_CONTRACT.md#reported-model-flops) sum the saved phase
  counters by job exit time. Unreported work remains unknown. A summary
  flagged as incomplete may include counter conflicts and is an estimate.
- Ordinary batch queries and waits skip these reports. Use
  `logs RUN_ID --full --json` to inspect the original console tail.

## Peak Performance

| Model | FP32 | TF32 | FP16 | BF16 |
| --- | --- | --- | --- | --- |
| GeForce RTX 3090 | 35.6 | 35.6 | 71 | 71 |

Values are TFLOP/s per card from Table 9 of NVIDIA's [GA102 whitepaper
v2.1](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=44),
pages 44-45. They are dense rates at the published boost clock. The FP16 and BF16
values are the FP32-accumulate rows. The whitepaper also lists 142 for FP16 with
FP16 accumulate and doubled rates for sparse matrices, which are not used here.

GPUOps looks up the allocated UUIDs in the device cache when saving. If models
were missing at exit, a later query can recover MFU from the saved throughput
when the same UUIDs reappear. No additional GPU probe is needed. Other
models have no MFU until their documented values are added to `PEAK_TFLOPS` in
`src/gpuops/compute.py`. GPUOps does not guess from similar names.

## Reading the Values

- The average includes data loading, validation and checkpoint writes inside the
  phase. Papers often quote the speed of training steps alone, which is higher.
- Compare MFU between jobs with the same precision and exclusive cards. On a
  shared card the denominator is still the whole card, so neighbours lower the
  value. Do not add the MFU of jobs that share a card.
- FLOP/s and MFU describe hardware use. They do not show whether a model learned
  faster or better.
