# Python 3.12 / 3.15 performance study

Measured locally on 2026-12-21, macOS arm64, package baseline 4a68266.
Package implementation and supported Python versions were not changed.

## Recommendation

Implement batched velocity-axis interpolation in `AstroData.centering`, with
bounded spatial chunks if necessary to control temporary memory. This is a
much stronger measured opportunity than changing the Python minimum.
Keep 3.11 support for now: this optimization requires no newer Python feature.
Raising the floor to 3.12 is reasonable for maintenance reasons, but this study
provides no performance justification for doing so.

Do not replace the existing lazy-import implementation solely to use 3.15
features. Imports are already deferred; a replacement needs a separate controlled
prototype demonstrating simpler maintenance or lower startup cost. Do not adopt
JIT-specific code or threaded analysis based on these measurements.

## Method and limits

- CPython 3.12.16 (uv standalone) versus 3.15.3 (existing conda-forge build).
  These are environment comparisons, not an isolated measurement of interpreter
  changes: compiler, interpreter build, binary dependencies and allocators differ.
- Matching versions: NumPy 2.5.5, SciPy 1.18.1, Astropy 8.0.3,
  Matplotlib 3.11.2, Pydantic 2.14.4 and Pillow 13.0.0.
  Exact metadata is in `environment.json`.
- Three fresh processes per workload and interpreter, alternating execution order.
  Each process performs one first call and four warm calls. Warm figures below
  are medians of the twelve warm observations. Processes run sequentially.
- Deterministic random seed; float64 cube shape (64, 96, 96), about 4.5 MiB.
  Moments and centering include constructing/copying the AstroData input.
- FFT is a centered real 1D forward/inverse round trip of 262144 samples.
  Gaussian workload evaluates 100000 samples fifty times; it is not posterior
  fitting or an MCMC benchmark. FITS uses the supplied test3D.fits fixture.
  Plotting creates and draws a single image using Agg, without saving a file.
- Import times exclude interpreter startup. Raw results also record elapsed
  subprocess lifetime. File/font caches are warm; this is not disk-cold startup.
- Peak RSS is process high-water resident memory, including imports, input data,
  temporary allocations and all five calls. It is not incremental operation memory.
- Single-thread environment settings limit BLAS/OpenMP/Accelerate concurrency.
  No background-load or CPU-frequency control. Small differences need caution.
- Timed runs have no profiler attached. cProfile was run separately for centering
  on both versions. macOS denied sampling-profiler process-memory access both
  inside and outside the sandbox; `sampling315.txt` records the failure.
- Neither interpreter build supports JIT. Free-threaded execution, native lazy
  imports, MCMC, full channel-map examples, animation and large-cube scaling were
  not measured. No general claim about their speed follows from this study.

## Results

All times are milliseconds. RSS is MiB; values are rounded.

| Workload | 3.12 warm | 3.15 warm | 3.12 peak RSS | 3.15 peak RSS |
|---|---:|---:|---:|---:|
| Cube moments | 2.80 | 6.11 | 76.1 | 125.9 |
| Velocity centering, existing loop | 134.41 | 132.06 | 91.9 | 126.0 |
| Velocity centering, batched prototype | 1.18 | 3.46 | 105.3 | 162.8 |
| Centered FFT round trip | 3.45 | 5.45 | 65.8 | 105.0 |
| Gaussian evaluations | 11.10 | 10.95 | 51.3 | 58.5 |
| FITS read / frame processing | 2.31 | 2.22 | 79.7 | 94.2 |
| Image creation and canvas draw | 17.31 | 20.75 | 93.8 | 107.1 |

| Module import | 3.12 | 3.15 |
|---|---:|---:|
| analysis_utils | 61.47 | 74.44 |
| plot_utils | 192.24 | 204.93 |
| fft_utils | 21.68 | 29.36 |

First-call FITS processing was 143.29 / 164.95 ms; first image draw was
26.64 / 29.41 ms. First-call existing centering was 302.63 / 306.23 ms,
including the first SciPy interpolation import. The prototype imports SciPy
before its first timed call, so its first-call timing is not directly comparable.
Raw per-process first-call and warm observations are in `results.json`.

The measured 3.15 environment offers no broad speedup and often uses more RSS.
This does not establish that Python 3.15 itself causes either result. Repeating
with matched interpreter distributions/build settings is needed before choosing
a deployment interpreter based on these differences.

## Why centering is worth changing

Five calls construct and evaluate 46080 RegularGridInterpolator instances
(9216 spatial pixels per call). The deterministic profiles show repeated RGI
construction, argument validation, index lookup and evaluation dominating
centering. One RGI can interpolate all spatial pixels as trailing batch dimensions.

The warm prototype is approximately 114x faster on 3.12 and 38x on 3.15 for
this cube. Whole-process peak RSS rises by roughly 13 and 37 MiB respectively;
chunking merits evaluation before applying this to large cubes. This speedup
concerns velocity-only centering, not complete analysis or plotting workloads.

`check_batch.py` compares full arrays exactly, including NaNs and output dtype,
for float32, float64, complex64, complex128 and int32 inputs with ascending and
descending axes. All ten cases pass on both interpreters. Production changes
must preserve the existing dtype cast (SciPy can widen intermediate values),
coordinates and out-of-bounds behavior. Additional edge cases and a memory-bound
chunk size should be covered during implementation.

## Reproduction

From the repository root, with the dependencies above installed:

```sh
python benchmarks/run_study.py /path/to/python3.12 /path/to/python3.15
python benchmarks/summarize.py
/path/to/python3.12 benchmarks/check_batch.py
/path/to/python3.15 benchmarks/check_batch.py
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/plotastro-mpl OPENBLAS_NUM_THREADS=1 \
  /path/to/python3.15 -m cProfile -o /private/tmp/centering.prof \
  benchmarks/study.py centering
```

The original observations in `results.json` were captured before chunking was
implemented. On the current source, the `centering` workload measures the
production chunked implementation, so rerunning does not recreate that baseline
row. Use `centering_legacy` in `study.py` for the preserved per-pixel algorithm.
New runner executions write `results-new.json` by default, refuse to overwrite
existing results, and record package source hashes. Use `--output` for another
path. The original study made no package or minimum-version changes; subsequent
implementation results are documented in CHUNKING.md.
