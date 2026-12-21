# Chunked velocity-centering implementation benchmark

Measured on 2026-12-21 using the environments described in REPORT.md.

Three fresh processes per version, shape and implementation; each performs
one first call and four warm calls. Execution order alternates. Timings below
are medians of twelve warm calls, including input construction and a checksum.
Both paths import SciPy on first use. Tests and profilers were not running
during this timing pass. The historical path is reproduced in study.py;
the chunked path calls the production AstroData.centering implementation.

| Cube shape | Python | Legacy ms | Chunked ms | Speedup | Legacy / chunked peak RSS MiB |
|---|---|---:|---:|---:|---:|
| 64,96,96 | 3.12.16 | 141.50 | 1.55 | 91.5x | 96.5 / 96.5 |
| 64,96,96 | 3.15.3 | 139.24 | 2.90 | 48.1x | 127.2 / 130.5 |
| 64,256,256 | 3.12.16 | 991.80 | 15.04 | 65.9x | 210.1 / 182.9 |
| 64,256,256 | 3.15.3 | 984.42 | 23.49 | 41.9x | 226.3 / 211.9 |

The chunk planner estimates an 8 MiB temporary-array budget, allowing eight
widened arrays per batch. It tiles both spatial axes without flattening a
potentially strided cube. This is a heuristic for interpolation temporaries,
not a hard process-memory limit: input/output arrays, SciPy overhead and at
least one complete velocity spectrum are additional requirements. Process
peak RSS includes all imports, input copies and repeated calls. Allocator
behavior means small RSS differences should not be treated as exact savings.

Initial regression validation on both Python versions: 16 new centering tests passed;
the full tests/ suite reported 66 passed and one existing failure involving
np.longdouble preservation in los_utils.polarvel2losvel. That failure was
reproduced on both versions from an untouched 4a68266 archive. No unrelated
scalar-normalization change was made during the interpolation work.
The subsequent los_utils fix resolved that failure; the focused suite then
passed all 82 tests on both Python 3.12 and 3.15.

Coverage includes chunking in each spatial direction, exact values and NaNs,
dtype preservation (including extended precision), strided input, descending
coordinates, unchanged x/y and input data, integer conversion, ignored kwargs,
single-channel input and grids requiring no shift. Benchmark checksums agree
exactly between implementations on both versions for both cube sizes.

No Python minimum-version change is needed for this optimization.

Reproduce from the repository root:

```sh
python benchmarks/run_chunking.py /path/to/python3.12 /path/to/python3.15
MPLBACKEND=Agg MPLCONFIGDIR=/private/tmp/plotastro-mpl /path/to/python -m pytest -q tests
```

Raw observations: chunking_results.json. Earlier unchunked study: REPORT.md.
New runs write chunking_results-new.json by default and refuse to overwrite
existing files. Use --output to choose another path.

Subsequent full image-comparison results are in IMAGE_COMPARISON.md.
