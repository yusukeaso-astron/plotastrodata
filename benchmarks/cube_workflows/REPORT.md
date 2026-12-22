# Large-cube analysis and channel-map profiling

Measured 2026-12-21 on source revision `308e0dc6bdb3de7b7ee12693abaa0f74a465320e`.
Package hashes are in [source.json](source.json); production code was not changed.

**Implement spatial tiling inside moment calculation first.** On this 144 MiB
cube, the benchmark-only prototype lowers complete warm analysis time by about
27% on both runtimes and two-call process peak RSS by 47–53%. Next, arrange for
channel-map stretching and copying to operate on the displayed channels after
resolving full-data metadata, noise and automatic scaling. The selected-channel
prototype lowers warm plotting time by 18–25% and peak RSS by 36–38% with exact
pixel agreement for this explicitly scaled workflow.

These gains work on Python 3.12. There is no evidence here to require 3.15 or
drop 3.11; 3.11 was not measured. The newer interpreter alone does not remove
these allocation costs. Both runs use ordinary GIL-enabled builds, not the
free-threaded fitting environments. Cross-version timing differences are also
confounded by compiler/distribution differences.

![Timing and memory comparisons](comparison.png)

## Measurements

Times are seconds, medians of three fresh processes per cell, with two workflow
calls in each process. “Warm” is the second call. First-call figures exclude the
explicit import stage; plotting-array variants also exclude preload, compaction
and setup garbage collection. They are not interpreter-startup or end-to-end
cold-use measurements. Warm ranges show all three observations.

Peak RSS is the median macOS `ru_maxrss` high-water mark over each complete
two-call process, in MiB (1,048,576 bytes). It includes imports, preloads, output
validation, allocator caches and both calls; it is neither a per-stage increment
nor retained array size. An additional first-workflow high-water column is
provided to distinguish first use from the later process peak.

| Runtime | Workflow | First | Warm (range) | First-workflow HWM, MiB | Process HWM, MiB |
|---|---|---:|---:|---:|---:|
| 3.12 | Analysis, baseline | 0.538 | 0.212 (0.205–0.261) | 993 | 1,137 |
| 3.12 | Analysis, tiled moments | 0.454 | 0.155 (0.151–0.158) | 458 | 602 |
| 3.12 | Plot, FITS for each layer | 1.176 | 0.887 (0.882–1.049) | 1,040 | 1,270 |
| 3.12 | Plot, reused full array | 0.987 | 0.854 (0.850–0.872) | 1,183 | 1,407 |
| 3.12 | Plot, selected channels | 0.786 | 0.730 (0.716–0.730) | 563 | 792 |
| 3.15 | Analysis, baseline | 0.647 | 0.324 (0.321–0.331) | 1,014 | 1,015 |
| 3.15 | Analysis, tiled moments | 0.554 | 0.236 (0.224–0.241) | 418 | 481 |
| 3.15 | Plot, FITS for each layer | 1.203 | 0.954 (0.933–0.968) | 829 | 1,109 |
| 3.15 | Plot, reused full array | 1.024 | 0.901 (0.893–0.963) | 973 | 1,253 |
| 3.15 | Plot, selected channels | 0.796 | 0.718 (0.713–0.729) | 473 | 707 |

The baseline plotting first-use time is about 1.18/1.20 s, with another
0.18/0.25 s of explicit imports (3.12/3.15). Importing SciPy interpolation on
first centering is included in the first analysis call, explaining much of its
first/warm difference. Preloading the full cube for either array plotting
variant takes about 0.15 s, before compaction/setup, outside the table's plot
calls. Timing files record these stages separately. OS file and font caches
are warm; this is not a disk-throughput benchmark.

Warm stage medians, milliseconds (individual medians need not sum to the median
total):

| Workflow / stage | Python 3.12 | Python 3.15 |
|---|---:|---:|
| Analysis, baseline / read | 18.6 | 24.0 |
| Analysis, baseline / centering | 41.5 | 60.3 |
| Analysis, baseline / moment | 152.8 | 241.4 |
| Analysis, tiled moments / read | 17.3 | 24.1 |
| Analysis, tiled moments / centering | 39.7 | 60.6 |
| Analysis, tiled moments / moment | 98.4 | 151.6 |
| Plot, FITS for each layer / panels | 38.9 | 46.0 |
| Plot, FITS for each layer / color | 258.4 | 299.9 |
| Plot, FITS for each layer / contour | 89.9 | 97.7 |
| Plot, FITS for each layer / axes | 38.5 | 36.4 |
| Plot, FITS for each layer / save_png | 464.1 | 473.2 |
| Plot, reused full array / panels | 19.2 | 20.0 |
| Plot, reused full array / color | 250.1 | 294.8 |
| Plot, reused full array / contour | 78.6 | 85.9 |
| Plot, reused full array / axes | 38.1 | 35.7 |
| Plot, reused full array / save_png | 468.1 | 464.9 |
| Plot, selected channels / panels | 21.1 | 20.4 |
| Plot, selected channels / color | 115.9 | 117.6 |
| Plot, selected channels / contour | 73.4 | 75.1 |
| Plot, selected channels / axes | 37.8 | 36.2 |
| Plot, selected channels / save_png | 472.7 | 469.6 |

## What the profiles show

Timing and profiling are separate runs. Ten `cProfile` jobs cover all five
variants on both runtimes, profiling only the second workflow call, excluding
explicit imports, preload, correctness checks and archive writing. Summaries
are saved as `python312-*.txt` and `python315-*.txt`, with complete `.prof` files
for pstats inspection. Cumulative times overlap; do not add nested rows.
Deterministic profiler overhead is substantial for plotting's many Python
calls, so use the unprofiled timing table for performance comparisons.

**Moments are the main analysis cost.** On the unprofiled baseline, moments
take 153/241 ms, versus centering 41/60 ms and read/setup 19/24 ms (3.12/3.15).
The deterministic profiles attribute most moment time to `moment`, its `wmean`
helper, NumPy reductions and NaN-handling operations. The source constructs
cube-sized masked data, weights, normalized weights and variance temporaries.
`nansum` also performs NaN replacement/copying. These are good candidates for
bounded spatial work. Tiling reduces working-set size while summing the same
full spectra; no channel reduction is reordered by the prototype.

**Plotting does unnecessary full-cube preparation before channel selection.**
`add_color` calls `Stretcher.set_minmax` before `vskipfill`. In the profile,
set_minmax takes about 156 ms on 3.12 and 189 ms on 3.15, versus about 21/23 ms
for the preselected-channel variant. `_map_init` rereads/reprocesses input for
each color/contour layer. Constructor `_get_v` also performs a full public read
just to establish channel layout. `_read_one` multiplies by cfactor even when
it is one, generating another cube-sized array. Merely providing the full
preloaded array still stretches/reprocesses the full cube and retains the
source as well: its process RSS is higher, with only a small warm speed gain.

**Rendering/export is now the largest plotting stage.** Baseline PNG save takes
464/473 ms, about half the full warm workflow. The 3.15 cProfile call tree shows
two Figure draws during tight-bbox export, including QuadMesh rendering, axes,
text layout and PNG encoding. Speeding up data preparation cannot eliminate
this cost. `bbox_inches='tight'` is the existing default; changing it changes
output geometry and is not a transparent optimization.

The 3.12 cProfile rendering tree omits outer savefig/Figure.draw frames in this
environment, although stage timers and descendant rendering frames are present;
a repeat reproduced the omission. We do not infer rendering stage proportions
from that incomplete tree. A separate pure-Python `profile` diagnostic around
the second savefig call supplies those frames and confirms two Figure draws:
[python312-render.txt](python312-render.txt). Its tracing overhead is large;
its times must not be compared to unprofiled results. The helper and raw stdout
are archived, and the rendered pixels still match exactly.

The Python 3.15 sampling-profiler capability probe failed with macOS process
memory permission denial even for its own launched child. The message is
archived in [sampling_probe.txt](sampling_probe.txt). No elevated permissions
or security-setting changes were requested. There is no usable sampling flame
graph and no claim to have profiled inside native NumPy kernels.

## Recommended implementation order

1. **Bound moment working memory with spatial tiles.** Start with an internal
   memory budget, processing spatial tiles while retaining every selected
   velocity channel. The prototype uses 32 rows, invokes the existing public
   moment method on each slab and assembles maps, so it demonstrates the benefit
   without inventing a different moment formula. A production implementation
   should validate once, preserve validation order, channel-mask semantics,
   thresholds, NaNs, dtype promotion, longdouble, sigma_mom0 and input immutability.
   The prototype covers this float64 fixture only; it is not ready to replace
   the production method unchanged. Benchmark different tile sizes and larger
   channel counts before choosing a memory budget.
2. **Select channels before expensive per-pixel stretch/copies.** Resolve global
   noise and automatic limits from the same data as today, then stretch/render
   the selected planes. This prototype uses known noise and explicit color limits,
   so automatic noise/limits need separate coverage: selecting before those
   reductions could silently change the picture. Preserve missing-channel fill,
   velocity selection, contours, swap/flip/angle and beam behavior. Avoid an
   implicit cache of mutable user arrays; prefer an explicit prepared-data path
   or a clearly scoped per-operation plan.
3. **Use metadata-only channel setup where valid.** Avoid a full cube read in
   `_get_v` just to construct panels. Warm panel setup is only 39/46 ms versus
   19/20 ms with a supplied grid, so this is a smaller timing opportunity.
   Preserve rotated-WCS and processed-grid behavior rather than assuming header
   coordinates always equal the output coordinates. Initial memory benefits
   may not reduce the overall peak, which occurs later in this workflow.
4. **Investigate an optional faster rendering path afterward.** Uniform-grid
   image rendering or a preview export setting could be useful, but neither
   was benchmarked here. Test extents, pixel edges, NaNs, raster resolution,
   colorbars, vector exports and reference images before claiming equivalence.
   Keep full-quality output defaults. Avoid threading Matplotlib as a shortcut.

Do not simply skip unity multiplication without checking ownership and endian/
dtype behavior: a FITS array can be big-endian or file-backed, and changing
copy semantics can expose caller arrays to later mutation. Likewise, Python
3.12 typing syntax or native lazy-import migration does not target the measured
warm bottlenecks. There is no new evidence to revisit the earlier negative
lazy-import/typing performance assessment.

## Workloads, validation and environment

- A reproducible `(128, 384, 384)` float64 cube: 144 MiB of numerical data,
  Gaussian spectral line, smoothly varying spatial amplitude/velocity, fixed
  Gaussian noise (sigma 0.02), two NaN edge rows and an all-NaN spatial patch.
  FITS carries RA/Dec TAN, VRAD, Jy/beam, a 0.2 × 0.15 arcsec beam at 35 degrees,
  0.02 arcsec pixels and 0.1 km/s channel spacing. The off-zero velocity grid
  exercises real velocity-axis interpolation. Fixture generation is outside
  all measured processes; file path/hash and seed are in fixture.json.
- Analysis uses public `AstroFrame.read`, velocity-only `AstroData.centering`
  and moments 0/1/2 with default thresholds. The tiled alternative changes
  only the last step and does not introduce threads or processes within a job.
- Plotting displays every eighth channel in a 4 × 4 layout, using the same
  file for color and white 3/6/12-sigma contours, asinh stretch with explicit
  bounds, known sigma, beam overlays, axis/channel labels, grids and colorbar.
  It saves/closes one PNG via public savefig, including default tight cropping.
  Figure size is 12 × 12 inches, 100 dpi; final image is 1125 × 1016 pixels.
  [Rendered example](channel_map.png).
- Full-array and selected-array variants each start with the same full public
  FITS read outside plot calls. Selected-array setup copies only every eighth
  channel and releases the full data reference; planes still undergo the usual
  plotting pipeline. It is not a direct selective FITS reader. The selected
  preprocessing copy and setup garbage collection are outside timed plot stages
  but included in whole-process memory. Full-array source retention is deliberate
  to model reuse across layers/calls.
- Runs execute sequentially, reversing runtime and workload order on alternate
  repeats. There are 30 unprofiled processes/60 measured workflow calls, ten
  cProfile processes/20 diagnostic calls, and one supplemental rendering process/
  two calls. Explicit collection runs after validation between calls, outside
  workflow timing. Small repeat counts do not establish confidence intervals,
  thermal stability or general scaling across cube sizes and hardware.
- The parent uses psutil 7.2.2 to poll child RSS every 20 ms, outside the child.
  Samples and stage events are in timings.json. Short memory spikes can fall
  between samples; the child's cumulative ru_maxrss captures the process maximum.
  Per-stage high-water marks in raw records remain cumulative, not separate
  allocation peaks. Import/preload events are labeled call -1 in stage events;
  use those events for setup stages because loop records cover only workflow calls.
- [verify.py](verify.py) passed all **82 outputs**: all moment maps, velocity
  arrays and noise results match full baseline 3.12 results exactly, including
  dtypes; every rendered image matches its RGBA pixels exactly. Byte hashes,
  exact source/fixture matches and artifact paths are in validation.json.
  Images are checked after export outside timing. Figures are closed and
  garbage collected between calls. Scientific and image outputs plus isolated
  source live in disposable temporary storage; hashes and representative output
  remain archived here. Verification requires those temporary artifacts.
- This is a deterministic synthetic benchmark, not a regression run of every
  package feature. Automatic noise fitting, float32/longdouble cubes, rotated
  WCS, swapxy, free-threaded builds and vector output are not exercised here.
  The production test suite was not rerun because no production code changed.
  Benchmark Python files pass Ruff E4/E7/E9/F and git diff --check.

macOS 27.0.1 arm64. CPython 3.12.16 is the uv standalone Clang 23.1.3 build;
regular CPython 3.15.3 is conda-forge Clang 21.1.8. Both have GIL enabled and
JIT disabled. Matching versions: NumPy 2.5.5, SciPy 1.18.1, Astropy 8.0.3,
Matplotlib 3.11.2, Pydantic 2.14.4 and Pillow 13.0.0. Matching version strings
do not guarantee identical native-library builds. One-thread environment caps
are set for OpenBLAS, OpenMP and Accelerate; effective native pool sizes were
not independently instrumented. Ten logical CPUs were reported by the earlier
host study; these jobs are serial at the Python workflow level.

## Artifacts and reproduction

Raw [timings.json](timings.json), [summary.json](summary.json),
[profile_runs.json](profile_runs.json), profiles and validation records are
archived without changing package behavior or Python support metadata.
No commits were created. All writes of scientific data and benchmark renders
occurred in the disposable source folder, not the example output directories.

From the repository root, using fresh manifest/results names or a copied
benchmark directory for a new study:

```sh
python benchmarks/free_threading/prepare.py --output benchmarks/cube_workflows/source.json
/path/to/python312 benchmarks/cube_workflows/prepare.py
/path/to/python315 benchmarks/cube_workflows/run.py /path/to/python312 /path/to/python315 --output benchmarks/cube_workflows/timings-new.json
/path/to/python315 benchmarks/cube_workflows/run.py /path/to/python312 /path/to/python315 --profile --output benchmarks/cube_workflows/profile-runs-new.json
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 /path/to/python312 benchmarks/cube_workflows/render_profile.py python312 > benchmarks/cube_workflows/python312-render.stdout
/path/to/python312 benchmarks/cube_workflows/summarize.py
/path/to/python312 benchmarks/cube_workflows/verify.py
/path/to/python312 benchmarks/cube_workflows/plot.py
```

Prepare refuses to overwrite the manifest/fixture; run refuses to overwrite
results/profiles. `prepare.py` reads source.json beside itself. The runner needs
psutil only in its controlling interpreter; workers do not import it. Analysis
scripts read timings.json/profile_runs.json beside themselves; use copies with
those names to analyze a new study. Supplemental render reproduction should
also set MPLCONFIGDIR, OMP_NUM_THREADS and VECLIB_MAXIMUM_THREADS as in run.py.
The original temporary source/archive paths must remain available to verify the
archived run. The source manifest and worker SHA-256 protect provenance.
