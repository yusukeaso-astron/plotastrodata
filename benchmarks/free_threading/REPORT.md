# Free-threaded Python 3.15: compatibility and parallel-workload study

Measured on 2026-12-21. Free threading is promising for independent fitting
kernels, but does not materially improve this NumPy-heavy cube pipeline over
ordinary Python threads. Keep Python 3.12 support. Do not enable threaded MCMC
fits through the existing API without first removing shared mutable fitting state.

No production code, dependency requirements, Python minimum or public APIs were
changed. No commits were created. Experiments use a disposable copy of the
workspace package and tests at tracked revision 47754d3, including the untracked
velocity-centering tests. snapshot.json records package hashes and copy location.

The later state-isolation refactor is documented in
[the MCMC validation follow-up](../fitting_state/README.md). The timing and
source records below remain those of this original assessment.

## Environments and GIL verification

Four configurations were measured on macOS arm64, with ten CPUs reported by
os.cpu_count():

| Configuration | Interpreter | Runtime GIL |
|---|---|---|
| python312 | CPython 3.12.16, uv standalone | Enabled |
| python315 | CPython 3.15.3, existing conda-forge build | Enabled |
| python315t_gil | CPython 3.15.3 free-threaded build, uv standalone | Explicitly enabled with PYTHON_GIL=1 |
| python315t | Same free-threaded build | Default disabled; never forced off |

The paired free-threaded configurations isolate runtime GIL effects within the
same interpreter build and installed libraries. Ordinary 3.15 uses a different
compiler/distribution, so its slower cube timings cannot be attributed solely
to Python's GIL or version. Versions/build strings are archived in results.json.

NumPy 2.5.5, SciPy 1.18.1 and Pydantic 2.14.4 match across environments. The
free-threaded build reports Py_GIL_DISABLED=1. We check sys._is_gil_enabled()
after imports, before and after work, and inside tasks including child processes.
It remains False in all default free-threaded benchmark jobs. No PYTHON_GIL=0
or -X gil=0 override was used to suppress extension compatibility behavior.
[CPython documents that unsupported extensions can enable the GIL at import.](https://docs.python.org/3.15/howto/free-threading-python.html)

## Dependency compatibility

Binary-wheel resolution was checked individually for every declared dependency
at the existing regular-3.15 versions. Each installed dependency was then imported
in a fresh free-threaded process, preventing one GIL-enabling import from masking
another. Important submodules were exercised rather than relying only on top-level
package imports. Wheel resolution, imports and thread safety are separate claims.

| Dependency | Version | Observed result on macOS arm64 / 3.15t |
|---|---|---|
| NumPy | 2.5.5 | Compatible wheel; arrays and arithmetic exercised; GIL stays off |
| SciPy | 1.18.1 | Compatible wheel; interpolation, optimization and stats imports; interpolation/least-squares exercised with GIL off |
| Pydantic | 2.14.4 | Compatible core wheel; validated frames/beams exercised; GIL stays off |
| Matplotlib | 3.11.2 | Compatible wheel; Agg plotting tested serially; GIL stays off |
| Pillow | 13.0.0 | Compatible wheel; image composition tested serially; GIL stays off |
| emcee | 3.1.6 | Imports; existing serial fitting regression passes; GIL stays off |
| ptemcee | 1.0.0 | No published binary-only resolution; pure-Python source package installed and imports with GIL off; sampling not certified |
| dynesty | 3.2.0 | Imports with GIL off; nested sampling not benchmarked |
| corner | 2.3.0 | Imports with GIL off; concurrent plotting not tested |
| Plotly | 7.2.0 | graph_objects imports with GIL off; rendering not benchmarked |
| pypdf | 7.4.2 | Imports and serial PDF composition pass with GIL off |
| tqdm | 4.70.2 | Imports with GIL off; concurrent progress reporting not certified |
| Astropy | 8.0.3 | No usable wheel; unpinned resolution also finds none for this build |
| scikit-image | 0.26.0 | No usable stable-version wheel; see release-candidate check below |

An unpinned scikit-image resolution finds 0.27.0rc1. Installed after the main
benchmark, its marching_cubes extension produced the expected planar surface
(256 vertices, 450 faces) without warnings or enabling the GIL. This is evidence
for that release candidate and function, not approval to change the stable
production dependency. Core benchmark versions were not changed by installing it.

Astropy was not built from source. A missing wheel does not establish source
incompatibility, but prevents validating the full normal dependency stack through
published wheels here. FITS, sky-coordinate and Astropy-constant features therefore
remain unvalidated on 3.15t. fits_utils fails to import in the subset environment
because Astropy is absent. analysis_utils and fitting_utils import successfully
without enabling the GIL; plot_utils also imports, but FITS-backed features still
need Astropy. This is not a complete free-threaded support certification.

Successful imports do not make shared mutable objects safe to use concurrently.
In particular, [Matplotlib documents that it is not thread-safe](https://matplotlib.org/stable/faq/howto_faq.html#work-with-threads);
keep plotting serial or isolated in processes. [NumPy recommends independent
worker arrays or carefully managed read-only sharing](https://numpy.org/doc/stable/reference/thread_safety.html).
SciPy's [free-threaded support remains experimental](https://docs.scipy.org/doc/scipy/tutorial/parallel_execution.html).

Raw compatibility evidence: wheels.json, wheels_latest.json, imports.json,
installed.json and skimage_rc.json. installed.json was captured after the optional
RC installation and includes installed wheel tags.

## Workloads and method

The deterministic input is a float64 cube of shape (96, 256, 256), 48 MiB, with
a Gaussian line, a smooth spatial amplitude pattern and seeded Gaussian noise.
Inputs and coordinate arrays are read-only. Each task owns its AstroData or
optimizer state; no worker modifies a shared AstroData instance or input array.

1. **Cube analysis:** eight spatial slabs of shape (96, 32, 256). Each calls the
   public AstroFrame.read, velocity-only AstroData.centering, and AstroData.moment
   methods. It returns the complete three moment maps. Velocity interpolation
   and moments are separable across these spatial slabs; this does not justify
   tiling arbitrary spatial convolution or interpolation without boundary handling.
2. **Independent Gaussian fitting kernel:** 256 spectra sampled from the cube,
   grouped into eight tasks of 32 fits. Each uses scipy.optimize.least_squares
   with plotastrodata.fitting_utils.gaussian1d, fixed initialization/bounds,
   finite-difference derivatives and 1e-8 stopping tolerances. This is a
   deterministic least-squares kernel, not gaussfit1d's two-pass MCMC algorithm,
   and does not produce equivalent posterior uncertainties.

For each workload/configuration/backend, three fresh benchmark processes run one
first call and three warm calls. Reported warm times pool nine samples. Interpreter
and backend order alternate. Backends are direct serial execution, thread pools
of one/two/four workers, and a four-process spawn pool. Pools are reused within a
benchmark process. Process first-call timing includes lazy worker startup/imports;
warm times include task serialization, transfers and returned results. Shutdown
is outside the timed section. All benchmark jobs run sequentially on the host.

Input generation, imports, an unmeasured serial reference and array-equality
checks are outside timed sections. First-call figures therefore describe
execution with input/dependencies ready, not a cold end-to-end CLI invocation.
Thread/process creation is lazy and appears in the first map call. These are
small representative workloads, not large-cube or long-running MCMC scaling tests.

OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and VECLIB_MAXIMUM_THREADS were set to 1.
threadpoolctl did not identify a controllable native pool in the free-threaded
environment, so this records the requested limits rather than independent proof
of every library's internal thread count. CPU affinity/frequency and background
OS load were not controlled. Small timing differences should not be overinterpreted.

## Results

All values below are milliseconds, warm medians.

| Cube analysis | Serial | 1 thread | 2 threads | 4 threads | 4 processes |
|---|---:|---:|---:|---:|---:|
| Python 3.12 | 45.33 | 45.04 | 28.51 | 22.71 | 31.27 |
| Regular Python 3.15 | 75.18 | 78.69 | 50.98 | 36.80 | 51.98 |
| 3.15t, GIL enabled | 44.17 | 44.51 | 29.10 | 22.93 | 38.18 |
| 3.15t, GIL disabled | 45.34 | 46.03 | 29.39 | 22.73 | 36.96 |

Four threads give about 2x speedup over serial cube analysis on both 3.12 and
free-threaded 3.15. Disabling the GIL adds no material benefit to this pipeline.
This agrees with NumPy releasing the GIL for many numerical operations; the
controlled same-build comparison is 22.93 versus 22.73 ms with four threads.

| 256 Gaussian least-squares fits | Serial | 1 thread | 2 threads | 4 threads | 4 processes |
|---|---:|---:|---:|---:|---:|
| Python 3.12 | 117.36 | 128.42 | 141.06 | 168.91 | 32.51 |
| Regular Python 3.15 | 116.39 | 123.92 | 138.50 | 175.72 | 31.59 |
| 3.15t, GIL enabled | 120.93 | 138.52 | 146.42 | 183.45 | 33.55 |
| 3.15t, GIL disabled | 123.12 | 124.94 | 67.75 | 36.36 | 33.74 |

Here free-threaded execution matters: four threads improve on its serial time by
3.4x, and on four threads in the same GIL-enabled build by about 5x. The
one-thread/serial cost remains similar in the paired free-threaded build. Ordinary
Python threads make this callback-heavy fitting workload slower; processes work
well on Python 3.12 without requiring a newer interpreter.

Warm process throughput is competitive, but startup affects short batches:

| First call, 256 fits | 4 threads | 4 spawned processes |
|---|---:|---:|
| Python 3.12 | 166.14 | 297.47 |
| 3.15t, GIL disabled | 37.58 | 323.94 |

The thread pool is attractive for short fitting batches on an already-loaded
free-threaded interpreter. A persistent Python 3.12 process pool remains a good
alternative for sustained work; its warm 32.51 ms is comparable to free-threaded
threads at 36.36 ms. These numbers do not justify dropping 3.12.

Raw measurements also record parent-process high-water RSS. They include input
generation, serial references and validation, and exclude child-process memory;
they must not be used as a total-memory comparison against multiprocessing.
More workers also mean more simultaneous interpolation/moment temporaries.

## Correctness and regression coverage

- All 120 benchmark jobs compared complete outputs exactly against an unmeasured
  serial reference in their own environment, on every first/warm iteration.
  Output float64 dtypes and read-only source contents were checked.
- Complete cube outputs match exactly across all four configurations, and the
  tiled free-threaded result matches a separate whole-cube calculation exactly.
- Fit parameters match exactly between 3.12 and both free-threaded configurations.
  The regular conda 3.15 build differs by at most 6.14e-10 in a fitted parameter,
  below the 1e-8 optimizer stopping tolerance. Cross-build verification allows
  rtol=1e-8/atol=1e-9 for fits; within-environment parallel comparisons remain exact.
- Python 3.12: all 82 focused regressions passed. Regular 3.15: all 82 passed.
- Free-threaded 3.15: 54 available-subset tests passed, with two explicitly
  deselected Astropy-constant cases. The GIL stays disabled across pytest imports
  and the entire run. The selected suite includes numerical types, velocity
  interpolation, noise, general interpolation, serial emcee fitting, validated
  configurations, array plotting and PNG/PDF composition.
- The initial subset accidentally included those two Astropy-dependent cases:
  54 passed and two failed with ModuleNotFoundError. Initial logs are retained;
  the final subset names and deselections are explicit in tests315t.json.
- The full Astropy-dependent suite and root image-comparison example were not
  run on free-threaded Python. Existing MCMC fits were not run concurrently.

array_validation.json and whole_cube_validation.json record numerical checks.
Large .npy validation outputs live in the disposable source directory rather
than the repository. Test logs and GIL-state results are stored beside this report.

## Why existing MCMC fitting needs separate work

Code inspection of fitting_utils finds mutable module-level global_bounds,
global_progressbar and bar. EmceeCorner.__init__ assigns global_bounds and later
copies its current reference to self.bounds; concurrent constructors can interleave
those actions. The legacy prior callback logp also reads global_bounds. Initial
walker positions use np.random.rand, sharing a random stream across fits.

Disabling the GIL does not resolve this shared state, and ordinary threads can
also interleave these operations. The least-squares benchmark deliberately avoids
EmceeCorner and uses independent optimizer/model state. Before adding a threaded
MCMC backend, move bounds/progress state to per-fit objects/callbacks, provide
independent random state, and test concurrent fits with different bounds/seeds.
No thread-safety guarantee for the existing fitting API follows from import success
or from the deterministic-kernel timings.

## Recommended next steps

1. Consider an optional batch executor for independent cube analyses or these
   separable operations. ThreadPoolExecutor can provide the measured cube benefit
   on Python 3.12 already. Keep worker objects independent and plotting serial.
2. If deterministic Gaussian least-squares fits are a desired feature, prototype
   a distinct batch-fitting API with explicit executor selection: processes for
   ordinary Python and threads as an option on a verified free-threaded stack.
   Preserve existing MCMC behavior and uncertainty semantics.
3. Refactor/test fitting state before offering concurrent existing MCMC fits.
4. Treat free-threaded 3.15 as an optional experimental environment, not the
   default supported full stack, until Astropy packaging/runtime behavior and
   stable scikit-image support are validated on the target platform.

All of these can retain Python 3.12. No new Python syntax is needed for the
executor prototype, and there is no minimum-version increase justified here.

## Artifacts and reproduction

- prepare.py creates a source/test/fixture copy and source-hash manifest.
- check_wheels.py resolves dependencies without installing; --latest-missing
  checks unpinned Astropy/scikit-image. wheels.json predates ptemcee's pure-Python
  source installation and the later scikit-image RC installation.
- audit_imports.py and import_probe.py check each import in a fresh process;
  imports.json records the environment before the scikit-image RC was installed.
- worker.py contains the representative kernels and full-array validation.
- run.py runs all four configurations sequentially and refuses to overwrite an
  existing timing file. It saves validation arrays under the disposable source.
- run_subset.py runs only the explicitly listed dependency-available regressions,
  changes into the supplied source directory, and records final GIL state.
- summarize.py reads the archived timing table without rerunning experiments.

Example from the repository root, after installing the matching environments:

```sh
python benchmarks/free_threading/prepare.py --output /private/tmp/ft-snapshot-new.json
# Substitute the printed copy path and your executable paths:
python benchmarks/free_threading/run.py /private/tmp/plotastro-ft-EXAMPLE \
  /path/to/python3.12 /path/to/python3.15 /path/to/python3.15t \
  --output /private/tmp/ft-results-new.json
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/plotastro-mpl OPENBLAS_NUM_THREADS=1 \
  /path/to/python3.15t benchmarks/free_threading/run_subset.py \
  /private/tmp/plotastro-ft-EXAMPLE --output /private/tmp/ft-tests-new.json
python benchmarks/free_threading/summarize.py
```

Normal 3.15t operation must begin without PYTHON_GIL or -X gil overrides; the
runner explicitly enables the GIL only for its paired control configuration.
Source-build compatibility for missing dependencies, longer MCMC workloads,
other platforms and comprehensive race detection remain outside this study.
