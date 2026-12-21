# Full reference-image validation

Run on 2026-12-21 in disposable source copies under:

`/private/tmp/plotastro-image-r6f7ieaq`

The copies include the current package, all tests (including the untracked
velocity-centering tests), example.py, the root image test and example fixtures.
Package and test-file bytes were verified against the workspace after the run.
The tracked source is at 47754d3. Neither run modified workspace figures.

| Python | Result | Duration | Reference images |
|---|---|---:|---:|
| 3.12.16 | 83 passed | 27.85 s | 16 passed |
| 3.15.3 | 83 passed | 55.95 s | 16 passed |

Both runs used Agg, independent writable MPLCONFIGDIR directories, and one
BLAS/OpenMP thread. Runs overlapped and included font-cache initialization,
so elapsed durations are test-run records, not performance comparisons.
Fontconfig emitted cache-write warnings; both test runs completed successfully.

The unmodified root test excludes animation and compares RGB histograms:
0.7% tolerance except corner.png, which uses 2%. This is not pixel equality.
The channel-map result is close to the threshold; examples use unseeded
stochastic calculations, so these passes do not establish deterministic margins.

| Image | 3.12 difference % | 3.15 difference % | Tolerance % |
|---|---:|---:|---:|
| boxcar.png | 0.324971 | 0.324971 | 0.7 |
| chain.png | 0.005325 | 0.023602 | 0.7 |
| corner.png | 1.709636 | 1.468128 | 2.0 |
| fftcentering.png | 0.268461 | 0.268461 | 0.7 |
| grid.png | 0.199964 | 0.199964 | 0.7 |
| noise.png | 0.318948 | 0.180965 | 0.7 |
| numpyfft.png | 0.217089 | 0.217089 | 0.7 |
| streamer.png | 0.208107 | 0.208107 | 0.7 |
| test2D.png | 0.000000 | 0.000000 | 0.7 |
| test2Drgb.png | 0.373233 | 0.373233 | 0.7 |
| test3D_0.png | 0.685251 | 0.696356 | 0.7 |
| test3D_1.png | 0.241409 | 0.238906 | 0.7 |
| testPV.png | 0.419615 | 0.419615 | 0.7 |
| testloglogPV.png | 0.088702 | 0.088702 | 0.7 |
| testprofile.png | 0.177047 | 0.175107 | 0.7 |
| testslice.png | 0.091682 | 0.091682 | 0.7 |

Logs and exact differences are retained in the disposable run directory:
`python312.log`, `python315.log`, `image_differences.json` and source manifests.

Each disposable copy was tested from its own root using:

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/writable/cache OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /path/to/python -m pytest -q -s
```

Artifact review retained the original raw measurements unchanged, corrected
the stale longdouble failure note, clarified historical versus current centering
measurements, added overwrite protection and source provenance for future runs,
and generalized the summarizer to both result formats and arbitrary versions.

The updated broad benchmark runner also completed all 60 subprocesses in a
separate smoke run; recorded source hashes were verified against the workspace.
Those fresh measurements are retained as `review-benchmark.json` in the
disposable run directory and do not replace the archived timing tables.
Ruff (E4/E7/E9/F) and git diff --check passed for the reviewed artifacts.
