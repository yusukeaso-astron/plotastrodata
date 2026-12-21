# MCMC state-isolation refactor validation

The subsequent fitting_utils refactor removes module-level bounds/progress state
identified in the free-threading study. Existing benchmark timing files describe
the earlier source; this follow-up validates actual concurrent MCMC correctness,
not a new speed claim.

Each fitter copies constructor bounds/percentiles, binds its own prior and owns
its progress setting. Each fit call creates an independent RandomState stream,
used for both initialization and sampler proposals. `fit(seed=...)` makes a run
reproducible without advancing NumPy's global random stream. Both sampler APIs
use the legacy RandomState protocol; no shared global seeding is performed.

Progress updates occur while consuming the sampling iterator in the calling
thread. Spawned likelihood workers receive pickleable callbacks and explicit
bounds, without progress objects. Separate fits may use separate process pools.
The old import-time process-wide RuntimeWarning suppression was also removed.

Behavior changes to review:

- Use `fit(seed=...)` instead of `np.random.seed` for MCMC reproducibility.
- Standalone `logp` requires explicit bounds; `fitter.logp(parameters)` remains
  bound to the instance's own bounds.
- Progress counts sampling iterations, not prior/likelihood evaluations.
- Likelihood process pools use spawn on every platform. Importable module-level
  callbacks and guarded script entry points are required when `ncores > 1`.

Validation on 2026-12-21:

| Environment | Result |
|---|---|
| Python 3.12.16 | 114 focused tests passed |
| Free-threaded Python 3.15.3 | 86 available-subset tests passed; two Astropy-dependent cases deselected |
| Free-threaded GIL state | Disabled before and after the full available-subset run |
| Documentation | Sphinx HTML build passed with warnings treated as errors; notebook execution disabled |
| Static checks | Ruff E4/E7/E9/F on changed code/tests; CI-equivalent fatal selection on package/tests; git diff --check |

There are 32 new regression cases, covering ordinary emcee and parallel-tempered
ptemcee, different bounds and seeds, mixed progress settings, exact seeded
serial/concurrent agreement, simultaneous fits with separate spawned likelihood
pools, progress ownership/cleanup, NumPy global random-state preservation,
repeated seeds/trials, invalid seeds and equality with direct reference sampler
chains. Gaussian convenience fits are also compared serially and concurrently,
including preservation of an extended-precision sigma scalar.

The free-threaded environment still lacks Astropy; the complete dependency-bound
suite and image examples were not rerun on it. Thread-safe user callbacks and
separate fitter instances are required. Concurrent methods on one instance,
mutation of callback data and plotting in worker threads are outside the contract.

Use the spawn-safe runner to repeat checks from the repository root:

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/plotastro-mpl OPENBLAS_NUM_THREADS=1 \
  /path/to/python3.12 benchmarks/fitting_state/run_tests.py \
  --output /private/tmp/mcmc312-new.json
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/plotastro-mpl OPENBLAS_NUM_THREADS=1 \
  /path/to/python3.15t benchmarks/fitting_state/run_tests.py --available-only \
  --output /private/tmp/mcmc315t-new.json
```

The free-threaded runner asserts that the GIL remains disabled. Final logs and
state records are `python312-final.txt/json` and `python315t-final.txt/json`.
Earlier `python315t.txt/json` contains the preceding successful run before the
last three regression cases were added. source.json fingerprints the final
implementation and relevant tests. User documentation is in docs/fitting.rst.
No commits were created and the Python minimum/dependency requirements were not
changed.

Subsequent complete-MCMC execution benchmarks and backend recommendations are
in [mcmc_parallel/REPORT.md](../mcmc_parallel/REPORT.md).
