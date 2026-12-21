# Native lazy imports and Python 3.12 typing assessment

Measured on 2026-12-21. Recommendation: keep the existing implementation and
Python 3.11 minimum for now. The native-import prototype is functional on 3.15
but offers no useful FFT/FITS speedup and adds compatibility branches. The
3.12 typing migration needs runtime repairs and changes introspection and JSON
Schema output without demonstrating a performance benefit.

## Scope and reproducibility

Production package code, minimum-version metadata and existing user changes
were not edited. All variants were created in disposable source copies of the
workspace at tracked revision 47754d3, including the untracked centering tests.
`results.json` records exact package hashes for every variant, interpreter build
information, dependency versions, test outcomes, timings and behavior probes.
The source-copy location is recorded in its snapshot metadata.

Environments: CPython 3.12.16 (uv standalone, Clang 23.1.3) and 3.15.3
(conda-forge, Clang 21.1.8), macOS arm64. Both use NumPy 2.5.5, SciPy 1.18.1,
Astropy 8.0.3, Matplotlib 3.11.2 and Pydantic 2.14.4. Neither build supports JIT.
Compare variants within each interpreter; build differences prevent attributing
cross-version differences solely to Python. This study did not test Python 3.11.

Regression suites ran before timings. Measurements ran sequentially in fresh
processes, alternating interpreter and variant order, using Agg and single-thread
BLAS/OpenMP/Accelerate settings. No profiler was attached. OS/file/font caches
were warm, and startup timings exclude interpreter launch. Total subprocess
elapsed times are recorded separately. These short local workloads have noise;
there are no CPU-frequency controls or statistical confidence guarantees.

## Native lazy-import prototype

The chosen module is `fft_utils.py`. It has two deferred package imports and
existing tests that verify pure array FFTs avoid FITS, Astropy and plotting imports.
Matplotlib's function-local import was deliberately retained.

- `baseline`: unchanged source snapshot.
- `native`: declares fits_utils and other_utils in `__lazy_modules__` and imports
  fits2data and close_figure at module scope on 3.15. On older interpreters it
  retains local imports. Per-call aliases avoid Python's local-name scoping
  problem when a fallback import exists in the same function. Patch: native.patch.
- `native_unconditional`: negative control with those same top-level imports on
  all interpreters. Python 3.12 ignores the lazy declaration, making them eager.
  Patch: native_unconditional.patch. This control is not suitable for adoption.

The guarded prototype adds a net twelve source lines and retains the historical
re-export helper. Dropping only Python 3.11 would not eliminate the fallback:
Python 3.12 through 3.14 still lack native lazy imports.

### Behavior

| Check | Baseline | Guarded native |
|---|---|---|
| Focused suite, Python 3.12 | 82 passed | 82 passed |
| Focused suite, Python 3.15 | 82 passed | 82 passed |
| Array-only FFT avoids heavy imports | Yes | Yes on both |
| Named export identity | Preserved | Preserved on both |
| Runtime FFT annotations | Resolve | Resolve on both |
| FITS numerical checksums | Match across runs/versions | Match baseline |
| FITS without plotting loads pyplot | No | No |
| Missing FITS provider error | At first use | At first use |
| Later provider rebinding visible through re-export | Yes | Yes on 3.12; no after native resolution on 3.15 |

On 3.15, inspecting the guarded module dictionary without resolving bindings
shows genuine native `lazy_import` proxy objects. On 3.12 those names remain
absent until the existing re-export helper is used. Unknown names raise
AttributeError in both cases. The full suite also exercises FFT figure saving
and closing. This study did not rerun the root image-comparison example, since
no production plotting or numerical code was changed.

Native from-imports cache the resolved object. That differs from the current
helper, which fetches the provider's current attribute each time. It matters to
monkeypatching and dynamic rebinding even though ordinary numerical behavior and
all existing focused tests pass.

The unconditional control passes both FFT tests on 3.15 but fails the lightweight
import test on 3.12 (one failed, one passed): fits_utils, other_utils and Astropy
load eagerly. Its missing-provider error also moves to module import on 3.12.

### Performance

Import medians use seven fresh processes per interpreter and variant. FITS
first-call medians use five processes; warm FITS medians pool four subsequent
calls from each of those processes. Inputs use the supplied test2D.fits fixture.

| Measurement, ms | 3.12 baseline | 3.12 guarded | 3.15 baseline | 3.15 guarded |
|---|---:|---:|---:|---:|
| Import fft_utils | 21.75 | 21.85 | 29.59 | 29.64 |
| First FITS FFT call | 74.73 | 75.08 | 79.64 | 80.61 |
| Warm FITS FFT call | 0.530 | 0.547 | 0.517 | 0.536 |

There is no practical speed improvement here. Import-process peak RSS is about
30 MiB for both implementations. FITS-process peak RSS is about 50 MiB on 3.12
and 60 MiB on 3.15, with no meaningful within-version change.

The unconditional control's 3.12 import takes 91.90 ms and about 49 MiB peak RSS,
versus 21.75 ms and about 30 MiB for baseline. Its 3.15 import remains 29.64 ms.

A separate artificial benchmark repeatedly reads two re-exported attributes
20,000 times each after their providers have loaded. On 3.15, caching lowers
this from 20.50 ms to 0.201 ms; on 3.12 both remain around 19.7 ms. This is not an
FFT or FITS workload and does not justify the extra branches or changed rebinding
semantics. A future workload dominated by repeated module re-export lookups could
motivate a separate review of caching, independent of native lazy imports.

## Python 3.12 typing assessment

`typing312.patch` converts sixteen shared assignment aliases to PEP 695 `type`
statements in _input_types, _type_utils and _validated_types. This includes the
float/longdouble output union and Pydantic validated aliases. Neither generic
container behavior nor numerical calculations were deliberately changed.

The straightforward migration produces 81 passes and one failure on each
interpreter. pngpdf_utils uses RealScalar as an isinstance argument at two sites;
a TypeAliasType is not a runtime class or union and raises TypeError there.

`typing312_fixed.patch` additionally replaces those checks with the equivalent
concrete NumPy/Python scalar classes. It passes all 82 focused tests on each
version. Direct probes also verify longdouble preservation, unmodified array
objects, validated scalar coercion, nested beams and rejection of invalid beams.

Even after that repair, runtime contracts differ on both versions:

| Operation on FloatScalar | Assignment alias | PEP 695 alias |
|---|---|---|
| isinstance(1.0, FloatScalar) | True | TypeError |
| len(typing.get_args(FloatScalar)) | 2 | 0 |
| Equality with float union np.longdouble | True | False |
| Underlying union access | Alias itself | FloatScalar.__value__ |
| Pydantic TypeAdapter JSON Schema | Inline number schema | Named definition and reference |

`get_type_hints` returns the named alias rather than automatically expanding it
to its underlying union. Existing consumers expecting flattened union members
would need review. Named JSON Schema definitions can be useful, but are an
observable schema-format change rather than a transparent syntax cleanup.

### Typing performance

Seven fresh-process samples per variant found essentially unchanged import time
for the shared alias helpers: 22.01 versus 22.03 ms on 3.12; 29.52 versus 29.82 ms
on 3.15 (baseline versus repaired migration).

The initial three samples of the broader analysis/plot import path suggested a
3.12 startup reduction. A separate seven-process follow-up reversed that result,
so it is not a reliable benefit. The follow-up is archived in typing_refinement.json:

| Analysis/plot import, ms | Baseline median (min–max) | Repaired typing median (min–max) |
|---|---:|---:|
| Python 3.12 | 176.25 (173.12–296.46) | 181.97 (175.36–213.31) |
| Python 3.15 | 216.10 (200.79–401.56) | 210.22 (198.73–256.29) |

Warm construction of 1,000 AstroFrames and 1,000 Beams per call took 7.22 versus
7.34 ms on 3.12, and 7.70 versus 7.85 ms on 3.15. Those differences do not show a
validation-speed improvement. The checks include preserving longdouble values
and coercing an ordinary numeric string to a Python float.

### Would a 3.12 minimum help maintainability?

There are genuine opportunities, but their scale is small:

- New generic function syntax could remove the separate ParamSpec/TypeVar
  declarations for _need_multipixels and kwargs2instance. Inspection identified
  these sites; this study did not migrate or statically type-check them.
- A named generic _PerDataset alias could express its type parameter locally.
  Its runtime annotation shape would also need review; it is not simply a shorter
  spelling of the existing expanded union.
- Explicit named aliases and their lazy evaluation help describe recursive types
  and reusable schemas. The current aliases are already concise and mostly
  nonrecursive. They do not currently eliminate the need for NumPy or for the
  annotation-resolution and re-export helpers.
- Python 3.12 does not provide the general deferred-annotation behavior introduced
  in 3.14. Dropping 3.11 alone would not let us remove compatibility handling for
  runtime inspection on 3.12 and 3.13.

The measured and inspected benefits do not justify dropping 3.11 solely for
this migration. Raising the minimum may still be a future maintenance decision,
but it should accompany a concrete feature or simplification worth the runtime
compatibility changes. Keeping 3.12 support still requires older-version paths
for native lazy imports regardless of the 3.11 decision.

## Artifacts and rerunning

- prepare.py creates fresh copies and writes reviewable patches beside itself.
- run.py runs ten suites (including the intentionally failing controls) and
  collects 126 fresh-process behavior/timing observations into a new output file.
- refine_typing.py collects 28 additional validation/startup observations.
- summarize.py reads both archived result files without running benchmarks.
- Per-variant python312/python315 text files contain all suite outputs.

```sh
python benchmarks/runtime_features/prepare.py
# Substitute the printed path below:
python benchmarks/runtime_features/run.py /private/tmp/plotastro-features-EXAMPLE \
  /path/to/python3.12 /path/to/python3.15 --output /private/tmp/features-new.json
python benchmarks/runtime_features/refine_typing.py /private/tmp/plotastro-features-EXAMPLE \
  /path/to/python3.12 /path/to/python3.15 --output /private/tmp/typing-new.json
python benchmarks/runtime_features/summarize.py
```

Timings and regression logs describe the disposable variants, not changes applied
to the production package. Existing raw files are not overwritten by the runners;
choose new output paths. Suite logs and patch files are regenerated by their
respective scripts. No commits were created.

References: [Python 3.15 lazy imports](https://docs.python.org/3.15/reference/simple_stmts.html#lazy-imports),
[Python 3.12 type aliases](https://docs.python.org/3.12/library/typing.html#type-aliases),
[Python 3.12 typing changes](https://docs.python.org/3.12/whatsnew/3.12.html#new-features).
