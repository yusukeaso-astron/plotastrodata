# MCMCBatch performance study

Measured 2026-12-21 against the package source hashes in [source.json](source.json).
This study exercises the public batch API, following the earlier
[whole-fit executor study](../mcmc_parallel/REPORT.md).

Use a reusable process-backed `MCMCBatch` for sustained throughput on Python
3.12. On free-threaded 3.15, threads are a useful explicit option for short
sequences and shared input arrays: they avoid substantial process startup costs.
Processes still win steady-state throughput in these workloads. Keep Python
3.12 support; these measurements do not justify requiring 3.15 or dropping 3.11.

Use `keep_samples=False` when only fitted parameters and intervals are needed.
It dramatically reduces retained result buffers and serialization size, but did
not reliably accelerate these fits. It still constructs sampler chains and
computes summaries; it is not a streaming or chain-free sampler.

![Warm batch execution](warm_backends.png)

## Warm execution

Milliseconds per eight-fit batch; cells are **full results / summary only**.
Warm means calls two and three on the same batch object. The 256-step matrix
has three independent benchmark processes per cell, hence six warm timings.
Raw observations include ranges, first calls and shutdown measurements.

| Runtime | Sampler | Serial | 4 threads | 4 processes |
|---|---|---:|---:|---:|
| 3.12 | emcee | 241.8 / 238.4 | 347.4 / 348.7 | 69.1 / 68.1 |
| 3.12 | ptemcee | 626.7 / 627.1 | 906.3 / 904.3 | 173.7 / 173.1 |
| 3.15 FT | emcee | 238.2 / 242.9 | 74.9 / 73.6 | 70.8 / 69.6 |
| 3.15 FT | ptemcee | 631.6 / 624.1 | 212.4 / 212.6 | 176.7 / 176.5 |
| 3.15 FT, GIL on | emcee | 244.0 / 241.8 | 349.2 / 345.1 | 67.8 / 68.5 |
| 3.15 FT, GIL on | ptemcee | 625.6 / 625.9 | 926.6 / 906.5 | 176.1 / 176.6 |

Regular 3.12 threads are slower than serial for this Python-heavy likelihood.
Free-threaded threads provide about 3× serial throughput. Enabling the GIL on
the same 3.15 build removes that gain, supporting the interpretation that the
thread improvement comes from parallel execution rather than a version change.
Warm processes deliver about 3.4–3.6× serial throughput with four workers.

At 1,024 steps, medians of four warm calls per cell were:

| Runtime | Sampler | Serial | 4 threads | 4 processes |
|---|---|---:|---:|---:|
| 3.12 | emcee | 934.8 / 948.2 | — | 253.8 / 255.0 |
| 3.12 | ptemcee | 2498.7 / 2535.6 | — | 693.6 / 698.7 |
| 3.15 FT | emcee | 929.5 / 932.0 | 289.4 / 293.0 | 251.8 / 256.8 |
| 3.15 FT | ptemcee | 2492.7 / 2518.1 | 825.0 / 826.8 | 695.6 / 753.2 |

The longer matrix omits 3.12 threads, already slower at 256 steps. Summary-only
results show no consistent speed benefit, including a noisy slower 3.15 process
ptemcee cell (699–845 ms across four warm calls). These small repeat counts do
not support interpreting small timing differences as improvements.

## Pool reuse and startup

Median sum of construction, three timed `fit` calls and shutdown, in milliseconds,
for 256-step batches. Cells are **full / summary**. Fresh constructs and closes
three separate batches; reused uses one batch and pool for all three calls.
Verification and worker probes between calls are excluded from this sum.
Fresh cells have two independent repeats; reused cells have three.

| Runtime | Sampler | Backend | Fresh pools | Reused pool |
|---|---|---|---:|---:|
| 3.12 | emcee | thread | 1070.3 / 1038.9 | 1036.2 / 1046.6 |
| 3.12 | emcee | process | 1541.3 / 1518.0 | 650.0 / 650.3 |
| 3.12 | ptemcee | thread | 2701.9 / 2707.5 | 2727.5 / 2711.4 |
| 3.12 | ptemcee | process | 832.8 / 787.9 | 605.4 / 608.2 |
| 3.15 FT | emcee | thread | 226.8 / 224.6 | 223.9 / 222.5 |
| 3.15 FT | emcee | process | 1631.0 / 1613.0 | 685.7 / 675.4 |
| 3.15 FT | ptemcee | thread | 623.9 / 636.3 | 631.0 / 626.6 |
| 3.15 FT | ptemcee | process | 838.5 / 837.2 | 637.9 / 636.1 |

For full emcee results, the first process-backed call takes 460 ms on 3.12 and
474 ms on 3.15 FT, compared with 69 and 71 ms warm. The corresponding first
thread calls are 346 and 75 ms. Process startup is lazy and included in the
first fit; construction alone is not a meaningful startup measurement.
Ptemcee first process calls are 246 and 265 ms, versus 174 and 177 ms warm.
These differences also reflect sampler-specific import paths and prior parent
reference work; they are not universal interpreter startup constants.

Process reuse matters: three short full-result emcee batches fall from 1.54 s
to 0.65 s on 3.12 and 1.63 s to 0.69 s on 3.15 FT. Thread reuse makes little
difference here. For three 1,024-step full-result batches on 3.15 FT, threads
finish emcee in 0.87 s versus processes in 1.22 s; ptemcee favors processes,
2.20 s versus 2.47 s. Choose based on expected batch count and likelihood cost,
not just the fastest warmed call.

## Result retention and transfer

Retained NumPy owner buffers for **all eight results**, in KiB (1,024 bytes).
These count storage reachable through array views, not just visible array sizes.
Both Python versions produce the same sizes.

| Steps | Result/backend | emcee | ptemcee |
|---|---|---:|---:|
| 256 | Full, serial/thread | 769.125 | 2,305.125 |
| 256 | Full, process | 577.125 | 577.125 |
| 256 | Summary, any backend | 1.125 | 1.125 |
| 1024 | Full, serial/thread | 3,073.125 | 9,217.125 |
| 1024 | Full, process | 2,305.125 | 2,305.125 |
| 1024 | Summary, any backend | 1.125 | 1.125 |

Full serial/thread results keep chain views whose owners include burn-in;
ptemcee also retains other temperatures. Process serialization compacts these
views into returned arrays. Summary-only results retain 1,152 bytes of numerical
buffers across eight fits; `popt` no longer keeps a chain alive.

At 1,024 steps, pickling the eight-result list with the highest protocol yields
about 2,307 KiB for full results versus 2.6–2.8 KiB for summaries. At 256 steps,
full results use about 579 KiB. This is a serialization-size proxy, not measured
executor wire traffic: actual messages use per-job envelopes and may use a
different protocol. Result objects and Python overhead are not in buffer counts.

Do not infer total peak RAM reductions from these numbers. Chains still exist
during sampling. Raw RSS high-water marks include reference/validation work and
allocator caches; summing process RSS double-counts shared pages. Fresh-pool
records can contain twelve child PIDs across separate lifetimes, so their RSS
sums are not simultaneous memory measurements.

## Method and correctness

- Eight independent three-parameter Gaussian fits, 129 channels, 12 walkers,
  fixed input noise and parent batch seed; 25% burn-in. Ptemcee uses three
  temperatures. Each fit has `ncores=1`, progress disabled, four outer workers.
- Inputs are read-only shared arrays within the caller. Each benchmark job runs
  one unmeasured serial reference followed by three timed public `MCMCBatch.fit`
  calls. Task preparation and reference work are outside timing; result creation
  and process result transfer are included. Runs execute sequentially, with
  configuration/backend/result-mode order reversed on alternate repeats.
- 108 short-matrix jobs, 32 fresh-pool jobs and 40 longer jobs: 540 timed batches,
  4,320 timed fits and 1,440 reference fits. This is a representative cheap
  likelihood, not a sweep of worker count, input size or scientific models.
- Every timed batch exactly matches its serial reference in array values,
  dtypes and seeds; input hashes remain unchanged. All summary results have
  `samples is None` and `lnp is None`.
- Worker identity probes verify all four workers and stable reused pools. Actual
  GIL state is checked after dependency imports and in workers. Probes inspect
  the private executor only after public fits, outside timing; no fits bypass
  the public API. Probe/validation pauses mean this is not an uninterrupted
  saturation or thermal study.
- [verify.py](verify.py) passed all 180 rows and 36 saved NumPy archives. Common
  arrays match full serial Python 3.12 results exactly across builds/backends and
  result modes. [array_validation.json](array_validation.json) records archive
  hashes. Archives and the isolated source snapshot are in disposable temporary
  storage, not committed artifacts; hashes remain in the report data.
- Package hashes match the unchanged working source. Worker code is frozen and
  SHA-256 recorded in each raw file. No production code changed in this study;
  the production test suite was not rerun for these benchmark-only additions.

Environment: macOS 27.0.1 arm64, ten logical CPUs; uv CPython 3.12.16 and
free-threaded 3.15.3, both Clang 23.1.3. NumPy 2.5.5, SciPy 1.18.1,
emcee 3.1.6, ptemcee 1.0.0 and Pydantic 2.14.4 match. JIT is disabled.
`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` are one;
native thread pools were not independently instrumented. Free-threaded runs
retain their default disabled GIL; a separate `PYTHON_GIL=1` short matrix is the
control. This fitting subset does not establish compatibility of all optional
plotting/FITS dependencies or all user callbacks with free threading.

## Reproduce

Run from the repository root with matching dependencies installed. Use fresh
output names; the runner refuses to overwrite results.

```sh
python benchmarks/free_threading/prepare.py --output /tmp/new-source.json
python benchmarks/batch_performance/run.py /path/to/python312 /path/to/python315t --phase matrix --source /tmp/new-source.json --output /tmp/new-matrix.json
python benchmarks/batch_performance/run.py /path/to/python312 /path/to/python315t --phase fresh --source /tmp/new-source.json --output /tmp/new-fresh.json
python benchmarks/batch_performance/run.py /path/to/python312 /path/to/python315t --phase long --source /tmp/new-source.json --output /tmp/new-long.json
python benchmarks/batch_performance/summarize.py
python benchmarks/batch_performance/verify.py
python benchmarks/batch_performance/plot.py
```

The last three commands read the archived files beside these scripts. Verification
also requires the original temporary snapshot/archives and matching workspace
package hashes; it will intentionally fail once those are removed or changed.
For a new study, place its three raw files beside copies of these analysis scripts
as `matrix.json`, `fresh.json` and `long.json` to analyze that study instead.
Raw data: [matrix.json](matrix.json), [fresh.json](fresh.json), [long.json](long.json).
