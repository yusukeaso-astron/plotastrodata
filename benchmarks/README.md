# Benchmark artifacts

These developer measurements compare local Python 3.12 and 3.15 environments.
They do not change the supported Python versions. Interpreter distributions and
compilers differ; timings are not an isolated comparison of Python releases.

- [REPORT.md](REPORT.md): initial profiling study on the pre-optimization source
  at 4a68266. Raw observations: `results.json`; environment versions:
  `environment.json`; deterministic profiles: `profile312.txt`, `profile315.txt`.
- [CHUNKING.md](CHUNKING.md): historical per-pixel interpolation versus the
  production chunked implementation. Raw observations: `chunking_results.json`.
- [IMAGE_COMPARISON.md](IMAGE_COMPARISON.md): subsequent full regression and
  reference-image checks in disposable copies of the current source.
- [runtime_features/REPORT.md](runtime_features/REPORT.md): isolated native
  lazy-import and Python 3.12 typing prototypes, behavior checks and timings.
- [free_threading/REPORT.md](free_threading/REPORT.md): dependency audit and
  serial/thread/process comparisons on regular and free-threaded Python.
- [fitting_state/README.md](fitting_state/README.md): subsequent MCMC state-isolation
  refactor and concurrent emcee/ptemcee regression results.
- [mcmc_parallel/REPORT.md](mcmc_parallel/REPORT.md): complete refactored MCMC
  batch benchmarks, startup/memory observations and executor recommendations.
- [batch_fitting/README.md](batch_fitting/README.md): reusable batch MCMC API
  implementation and Python 3.12/free-threaded 3.15 regression validation.
- [batch_performance/REPORT.md](batch_performance/REPORT.md): public MCMCBatch
  backend timings, pool reuse and summary-only result retention on Python 3.12
  and free-threaded 3.15.
- [batch_memory/README.md](batch_memory/README.md): subsequent compact full-result
  storage change and Python 3.12/free-threaded 3.15 regression validation.
- `sampling315.txt`: diagnostic from the unsuccessful macOS sampling-profiler
  attempt, retained to document the limitation rather than a usable profile.
- `study.py`: shared worker, including the historical interpolation algorithm,
  full-batch prototype and current production path. `BENCH_SHAPE` can override
  the default cube dimensions (velocity, y, x).
- `run_study.py`: runs the broad workloads sequentially in alternating fresh
  interpreters. On current source, `centering` measures the chunked implementation.
- `run_chunking.py`: compares the historical loop and current implementation for
  two cube sizes, alternating interpreter and implementation order.
- `summarize.py [results-path]`: summarizes either results format and discovers
  Python versions from the data.
- `check_batch.py`: full-array checks for the original unchunked prototype.
  Production regression coverage lives in `tests/test_velocity_centering.py`.

Run commands from the repository root. Both runners take two Python executable
paths, write to separate `*-new.json` files by default and refuse to overwrite
existing output. Choose another destination with `--output`. Future results
include package source SHA-256 hashes and explicit worker cube shapes.
Historical files are retained unchanged and lack source hashes.

The archived timing tables describe earlier runs, not newly measured performance
following every code change. The root image test compares RGB histograms against
reference images; it is not a pixel-for-pixel equality check and excludes animation.
