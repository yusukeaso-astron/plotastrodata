# Reusable batch MCMC API validation

The new fitting_utils API consists of MCMCTask, MCMCBatch and MCMCResult.
MCMCBatch owns a lazy reusable spawn-based process executor, an explicitly
selected thread executor, or serial execution. All individual fits use ncores=1
and disable per-fit progress bars. Results remain in task order.

The parent derives replayable Python-integer seeds before scheduling; explicit
task seeds take precedence. Per-task fit_options override common sampling
options. keep_samples=False omits chains/log probabilities and detaches the
best-fit vector so it does not retain a full sampler chain. Array values/dtypes
are preserved according to the underlying fitter, without recursive conversion
of task inputs. Process preflight checks pickleability before dispatch.

Validation on 2026-12-21:

| Environment | Final outcome |
|---|---|
| Python 3.12.16 | 155 focused tests passed |
| Free-threaded Python 3.15.3 | 127 available-subset tests passed; two Astropy-dependent cases deselected |
| Free-threaded GIL | Disabled before and after the available-subset run; callbacks also check state in process/thread workers |
| Documentation | Sphinx HTML passed with warnings treated as errors and notebook execution disabled |
| Documentation example | Complete process example executed successfully on Python 3.12 |
| Static checks | Ruff E4/E7/E9/F on changed code/tests, CI-equivalent fatal rules on package/tests, git diff --check |

There are 41 new batch regression cases covering both samplers, mixed samplers
in one pool, process/thread/serial modes, ordered results, option precedence,
seed replay and NumPy global RNG preservation, actual worker reuse after task
failure, context cleanup on exceptions, rejected simultaneous operations,
summary-only retained-buffer size, dtype/read-only input preservation, preflight
pickle errors, nested ncores rejection, integer validation, output path collision
checks and caller working-directory changes with reused process workers.

An initial free-threaded test failure was an overly strict test assertion that
unpickled arrays must own storage directly. NumPy can correctly reconstruct a
small array over a buffer. The corrected test checks retained buffer size, which
is the actual summary-memory contract. Initial logs are retained for context;
use the *-final.json and *-final.txt records for final results.

Python 3.12 support, dependency requirements and existing fit mathematics were
preserved. The only adjustment within EmceeCorner.fit is sharing the explicit
32-bit seed validator with the batch API. No commits were created. Existing
uncommitted changes, including the earlier fitting-state refactor, were retained.

The ordinary task-error path cancels queued work, drains active work and annotates
the original exception with its zero-based index. The executor remains usable.
A broken worker process still requires a new batch object; there is no automatic
retry or rollback of already-written chain files.

[Usage and lifecycle documentation](../../docs/fitting.rst) includes the complete
spawn-safe process example, thread/serial selection, seed semantics, per-task
options, summary results and output-file behavior. 
To repeat from the repository root with unused output paths:

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/plotastro-mpl OPENBLAS_NUM_THREADS=1 \
  /path/to/python3.12 benchmarks/fitting_state/run_tests.py \
  --output /private/tmp/batch312-new.json
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/plotastro-mpl OPENBLAS_NUM_THREADS=1 \
  /path/to/python3.15t benchmarks/fitting_state/run_tests.py --available-only \
  --output /private/tmp/batch315t-new.json
```

source.json records final code/test/documentation hashes. No timing claim is made
for the new adapter; earlier executor recommendations come from the independent
MCMC benchmarks in ../mcmc_parallel/REPORT.md.
