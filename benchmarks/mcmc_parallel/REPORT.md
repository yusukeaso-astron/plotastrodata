# Refactored MCMC parallel-execution benchmark

Measured on 2026-12-21. Adopt parallelism **between independent fits**, keeping
`fit(ncores=1)` inside each task. For sustained throughput and Python 3.12
compatibility, a reusable spawned process pool is the strongest general option
in this study. Free-threaded 3.15 threads are a useful alternative for short
batches, shared read-only inputs and avoiding multiple interpreter heaps.
Retain serial execution for small jobs that cannot amortize pool startup.

The existing `fit(ncores=...)` likelihood pool is not worthwhile for the tested
cheap Gaussian model. It remains potentially useful for much more expensive
likelihoods; that requires a separate workload-specific measurement.

No fitting implementation, public API, dependencies or Python minimum were
changed by this study. The pre-existing uncommitted state-isolation refactor was
preserved. No commits were created.

## Main result

Warm medians in milliseconds for a batch of **eight independent fits**, each
using 256 steps, 64 burn-in steps, 12 walkers and 129 spectral samples. ptemcee
uses three temperatures; emcee uses one. Compare execution backends within a
sampler, not the two samplers as equivalent amounts of work.

| Sampler / runtime | Serial | 4 threads | 4 spawned processes |
|---|---:|---:|---:|
| emcee, Python 3.12 | 238.80 | 343.77 | **64.63** |
| emcee, free-threaded 3.15 | 246.41 | 73.72 | **64.46** |
| ptemcee, Python 3.12 | 624.73 | 926.73 | **168.21** |
| ptemcee, free-threaded 3.15 | 618.68 | 204.09 | **171.27** |

The four-process pool gives roughly 3.6–3.8x serial throughput. Free-threaded
threads give roughly 3.0–3.3x; ordinary Python 3.12 threads slow this workload.

![Warm MCMC speedup relative to each runtime's serial baseline](speedup.png)

The bars show medians, not confidence intervals. The complete one/two/four-worker
observations and warm timing ranges are in matrix.json and summarize.py output.

## GIL control and environment

The main matrix also runs the **same** free-threaded interpreter with
`PYTHON_GIL=1`. This paired control avoids attributing all cross-version changes
to the GIL:

| 3.15t runtime state | emcee serial | emcee 4 threads | ptemcee serial | ptemcee 4 threads |
|---|---:|---:|---:|---:|
| GIL explicitly enabled | 241.09 | 344.98 | 629.11 | 941.27 |
| GIL disabled by default | 246.41 | 73.72 | 618.68 | 204.09 |

Disabling the GIL makes threaded fitting effective here; it does not provide a
large serial-fit speedup. Four processes remain similarly effective with either
GIL state because they execute fits in separate interpreters.

Interpreters are CPython 3.12.16 and CPython 3.15.3 free-threaded, both uv
standalone arm64 builds using Clang 23.1.3. The host reports macOS 27.0.1 and ten
CPUs. Matching packages: NumPy 2.5.5, SciPy 1.18.1, emcee 3.1.6, ptemcee 1.0.0
and Pydantic 2.14.4. The free-threaded build has no available/enabled JIT.
Exact build strings and package versions are recorded with each phase.

Free-threaded runs start without `PYTHON_GIL` or `-X gil` overrides and verify
that the GIL remains disabled before/after fitting, including in outer process
workers. No `PYTHON_GIL=0` override is used to mask unsupported imports. Only the
paired control explicitly enables the GIL. This is a fitting-only dependency
path; previous Astropy wheel limitations and general plotting thread-safety
limitations are not resolved or certified by this benchmark.

## Startup and longer chains

First-map timings include lazy thread/process startup and child imports. Parent
imports and an unmeasured serial correctness reference occur beforehand. These
are not cold CLI timings, and executor shutdown is excluded.

| Eight 256-step fits: first map, ms | Serial | 4 threads | 4 processes |
|---|---:|---:|---:|
| emcee, Python 3.12 | 236.14 | 347.18 | 468.13 |
| emcee, free-threaded 3.15 | 236.67 | 74.49 | 454.81 |
| ptemcee, Python 3.12 | 626.78 | 924.17 | 246.72 |
| ptemcee, free-threaded 3.15 | 614.38 | 200.78 | 256.89 |

A one-off short emcee batch cannot amortize process startup on Python 3.12;
serial execution beats a new process pool. On free-threaded 3.15, threads avoid
that startup cost. ptemcee performs more work and has a lighter import path in
this environment, so its process pool already wins over serial on the first map.

Longer-chain confirmation uses the same eight fits with **1,024 steps and 256
burn-in steps**:

| Warm 1,024-step batch, ms | Serial | 4 threads | 4 processes |
|---|---:|---:|---:|
| emcee, Python 3.12 | 958.70 | 1365.66 | **262.26** |
| emcee, free-threaded 3.15 | 963.64 | 293.87 | **268.91** |
| ptemcee, Python 3.12 | 2533.58 | 3784.60 | **683.36** |
| ptemcee, free-threaded 3.15 | 2488.88 | 819.25 | **681.19** |

The backend ranking persists. The first 1,024-step emcee map takes 660.90 ms
with four Python 3.12 processes versus 952.54 ms serially, so longer chains
amortize startup even for a single batch. On free-threaded 3.15 its four-thread
first map is 303.49 ms versus 657.05 ms for processes. For long ptemcee chains,
four free-threaded threads take 795.61 ms on the first map, while four processes
take 766.91 ms: a thread startup advantage is not a universal overall latency win.

## Existing per-fit likelihood multiprocessing

A separate phase measures **one fit** at 256 steps, comparing serial likelihoods
with the existing `fit(ncores=2/4)` implementation. It does not schedule whole
fits concurrently.

| Single fit, repeated-call median ms | ncores=1 | ncores=2 | ncores=4 |
|---|---:|---:|---:|
| emcee, Python 3.12 | **31.50** | 460.95 | 499.34 |
| emcee, free-threaded 3.15 | **29.74** | 461.09 | 491.64 |
| ptemcee, Python 3.12 | **79.27** | 207.53 | 232.27 |
| ptemcee, free-threaded 3.15 | **79.48** | 204.16 | 226.67 |

Repeated calls still create a new likelihood pool inside every `fit` call, as
specified by the current API. They are not warmed persistent likelihood pools.
The Gaussian callback is inexpensive, so startup and frequent task/data transfer
outweigh the work dispatched to those workers. Whole-fit scheduling amortizes
coordination over an entire chain and can reuse its outer pool across batches.
Do not nest these pools by enabling both batch processes and `fit(ncores>1)`
without a specific reason and resource budget.

## Memory observations

For the 256-step batch, the recorded process high-water RSS values are:

| Runtime / sampler | 4 threads: parent MiB | 4 processes: parent + observed worker-peak RSS sum, MiB |
|---|---:|---:|
| Python 3.12, emcee | 94.8 | 467.7 |
| Free-threaded 3.15, emcee | 121.5 | 556.2 |
| Python 3.12, ptemcee | 48.7 | 201.9 |
| Free-threaded 3.15, ptemcee | 69.9 | 248.5 |

The process column sums individually observed high-water RSS, not simultaneous
physical memory or proportional set size. Shared library pages can be counted
multiple times. Parent measurements include correctness references and returned
arrays; these are not incremental per-fit allocations. All expected outer workers
were observed. Inner likelihood-worker memory was not instrumented and is not
included in a comparable summed metric. Treat this as a coarse footprint
indicator, not a precise claim of a particular physical-RAM saving factor.

Threads avoid multiple interpreter heaps and can share read-only datasets.
Processes remain attractive when callback isolation or sustained throughput is
more important. Large external datasets were not transferred in these tests:
task descriptors are small and each worker constructs its own 129-sample input.
Large real inputs may change the tradeoff and should be measured separately.

## Workload, measurement and correctness

- Every task constructs a separate EmceeCorner using the public Gaussian-model
  likelihood path, different center-dependent bounds and an explicit task seed.
  Synthetic spectra have deterministic seeded noise, sigma=0.03, and varying
  amplitude, center and width. Inputs are read-only and checked for modification.
- Whole-fit backends always use `ncores=1` within each fit. Progress and plotting
  are disabled. Threads/processes execute the same eight fits in ordered maps.
- Returns include complete post-burn-in samples, log probabilities, best-fit
  parameters and all percentile arrays. Output dtypes are checked without casting.
  The eight-fit return payload is about 0.56 MiB at 256 steps and 2.25 MiB at
  1,024 steps; process timings include transferring those arrays back to the parent.
- Serial references and all exact array comparisons are outside timed intervals.
  Outer thread/process pools are reused for three timed maps per fresh process: first map plus two
  warm maps. Pool creation is lazy; first-map timing captures worker startup,
  while shutdown is outside the timed interval.
- Main matrix: three fresh benchmark processes per cell, six warm observations;
  serial, one/two/four threads and two/four spawned processes; three interpreter
  configurations and two samplers. This produces 108 benchmark jobs.
- Long and likelihood phases: two fresh processes per cell, four warm observations;
  each contributes 24 jobs. Total: **156 jobs, 468 timed maps, 3,240 timed fits**,
  plus 1,080 fits for independent serial references.
- Interpreter and backend order alternate. Benchmark subprocesses execute
  sequentially on the host; no tests/profilers run concurrently with timings.
  OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and VECLIB_MAXIMUM_THREADS are set to 1.
  Native thread counts were not independently instrumented for every build.
- OS caches are warm. No CPU affinity/frequency control, machine isolation or
  formal confidence intervals are provided. Raw warm ranges are available;
  small differences should not be overinterpreted.
- Chain lengths are fixed work budgets, not a claim that a real inference problem
  has converged. Seeded chains and posterior outputs are exactly equal between
  backends within each environment, so their sampled work is equivalent here.
  All 14 saved result archives also match Python 3.12's complete arrays exactly
  across the tested interpreter/GIL configurations.

Package and worker-source fingerprints, GIL states, expected worker counts,
unique job counts, finite timings and full-array outputs were validated by
verify.py. Package files still match the source snapshot made at study start.
Static checks and `git diff --check` pass. The implementation was unchanged, so
this study did not repeat the previously completed 114/86-test regression runs.

## Adoption recommendation

1. Keep the existing single-fit API and serial defaults. Add an optional batch
   executor only if a batch-fitting feature is wanted; preserve `ncores` as the
   existing within-fit likelihood-process setting.
2. For CPU-bound batches on Python 3.12, use a reusable spawn-based process pool
   and schedule complete fits. Each task owns a fitter and seed, calls
   `fit(ncores=1)`, and returns its results. Keep functions importable and guard
   script entry points. Reuse a caller-owned pool across short batches.
3. Offer threads as an explicit option on verified free-threaded 3.15 stacks,
   especially for startup-sensitive emcee batches or shared read-only data.
   Check the actual GIL state after importing the relevant dependencies, not
   only the interpreter build flag. User callbacks must be thread-safe; do not
   share one fitter between workers or plot from worker threads.
4. Start with two to four workers; those are measured here. Do not assume all
   available CPUs, nested pools, different callbacks or larger arrays improve
   throughput. For the tested small Gaussian, keep likelihood multiprocessing off.

This provides a portable process-based path without dropping Python 3.12, plus a
useful optional free-threaded path. The measurements do not support replacing
all process execution with threads or making free-threaded Python mandatory.

## Artifacts and reproduction

- source.json: disposable source-copy location and exact package hashes. The
  current working refactor was copied rather than reconstructed from Git HEAD.
- worker.py: complete MCMC tasks, serial references, GIL checks and RSS capture.
- run.py: alternating fresh-process controller with matrix/long/likelihood phases.
- matrix.json, long.json, likelihood.json: raw observations and environment versions.
- runtime.json: free-threaded interpreter and JIT state.
- verify.py / array_validation.json: source/job validation and saved-array comparisons.
- summarize.py: full timing tables including one/two-worker controls and ranges.
- plot.py / speedup.svg / speedup.png: standalone summary visualization.

Saved .npz chains remain under the disposable source directory, with paths and
hashes in array_validation.json. They are not added to the repository.

From the repository root, using matching dependency environments:

```sh
python benchmarks/free_threading/prepare.py --output /private/tmp/mcmc-source-new.json
python benchmarks/mcmc_parallel/run.py /path/to/python3.12 /path/to/python3.15t \
  --source /private/tmp/mcmc-source-new.json --phase matrix --output /private/tmp/mcmc-matrix-new.json
# Repeat with --phase long and --phase likelihood, using new output paths.
python benchmarks/mcmc_parallel/summarize.py
python benchmarks/mcmc_parallel/verify.py
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/plotastro-mpl \
  /path/to/python3.12 benchmarks/mcmc_parallel/plot.py
```

The controller refuses to overwrite a raw timing file. The summary, verification
and plotting scripts read the archived files beside themselves; they do not
substitute new measurements automatically. Runtime flags and dependencies must
remain comparable for a new study.
