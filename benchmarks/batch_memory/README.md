# Compact full MCMCBatch results

Full batch results now copy the returned post-burn-in samples and log
probabilities at the cold temperature into compact arrays at the worker result
boundary. Previously their views retained burn-in and, with ptemcee, all other
temperatures. The existing independent copy of popt remains necessary because
the best point can come from burn-in. Standalone EmceeCorner storage and fit
mathematics are unchanged. Summary-only results still omit both chain arrays.

Values, shapes, dtypes (including extended precision), seeds, ordering and
writeability are preserved. Returned sample/log-probability arrays no longer
share the sampler backing storage. Copying adds transient allocations while
the sampler arrays are alive; this reduces retained memory, not necessarily
peak sampling memory or fitting time.

Fourteen new regression cases cover real emcee and three-temperature ptemcee
fits through serial/thread/process backends, with zero and nonzero burn-in.
They compare exactly against standalone fits, including dtypes, and follow
NumPy/memoryview owners to ensure samples, log probabilities and popt retain
only their visible array bytes. Synthetic noncontiguous float32 and longdouble
chains additionally verify exact extraction and weak-reference release of both
original sampler buffers. The best-fit test includes a point in burn-in.

Validation on 2026-12-21:

| Runtime | Result |
|---|---|
| Python 3.12.16 | 169 tests passed in the tests directory |
| Free-threaded Python 3.15.3 | 141 available-subset tests passed, 2 Astropy-dependent tests deselected |
| Actual GIL on free-threaded runtime | Disabled before and after tests; fit callbacks check state in thread/process workers |

The free-threaded selection follows the prior fitting validation and does not
claim that unavailable optional dependencies were tested. See the adjacent
JSON files for exact selections and interpreter versions, and text files for
pytest output. These runs do not include the separate root image-comparison
script. Production/test/documentation hashes are in source.json.
Sphinx HTML passed with warnings treated as errors and notebook execution
disabled. Ruff E4/E7/E9/F on changed Python files and git diff --check passed.

The earlier [API benchmark report](../batch_performance/REPORT.md) remains a
historical measurement of the implementation before this change; its full
serial/thread result-retention figures no longer describe the current code.
No new throughput claim is made here. No commits were created.

To reproduce, use unused output filenames:

```sh
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 /path/to/python312 benchmarks/fitting_state/run_tests.py --output /tmp/batch-memory312-new.json
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 /path/to/python315t benchmarks/fitting_state/run_tests.py --available-only --output /tmp/batch-memory315t-new.json
```
