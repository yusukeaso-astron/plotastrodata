"""Representative isolated cube analysis and deterministic fitting kernels.

This is a benchmark harness, not a new public parallel-analysis API.
"""
# ruff: noqa: E402
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import sys
import sysconfig
import time

# The source snapshot comes before any installed plotastrodata package.
SOURCE = Path(os.environ['PLOTASTRO_BENCH_SOURCE'])
sys.path.insert(0, str(SOURCE))

import numpy as np
from scipy.interpolate import RegularGridInterpolator  # noqa: F401
from scipy.optimize import least_squares

from plotastrodata.analysis_utils import AstroData, AstroFrame
from plotastrodata.fitting_utils import gaussian1d


def gil_enabled():
    return getattr(sys, '_is_gil_enabled', lambda: True)()


def analyze_tile(task):
    data, v, x, y, expected_gil = task
    assert gil_enabled() == expected_gil
    d = AstroData(data=data, x=x, y=y, v=v, sigma=.03, beam=[2., 1., 0.])
    AstroFrame().read(d)
    d.centering(includexy=False, includev=True)
    d.moment()
    assert type(d.sigma_mom0) is float
    assert gil_enabled() == expected_gil
    return np.stack([d.mom0, d.mom1, d.mom2])


def fit_spectra(task):
    spectra, v, expected_gil = task
    assert gil_enabled() == expected_gil
    results = []
    for spectrum in spectra:
        def residual(parameters):
            return (gaussian1d(v, *parameters) - spectrum) / .03
        fit = least_squares(residual, [1., 0., 1.],
                            bounds=([0., -2., .2], [3., 2., 3.]),
                            ftol=1e-8, xtol=1e-8, gtol=1e-8)
        assert fit.success
        results.append(fit.x)
    assert gil_enabled() == expected_gil
    return np.stack(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('workload', choices=['cube', 'least_squares'])
    parser.add_argument('backend', choices=['serial', 'threads', 'processes'])
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--runs', type=int, default=4)
    parser.add_argument('--output-arrays', type=Path)
    args = parser.parse_args()
    initial_gil = gil_enabled()
    if sysconfig.get_config_var('Py_GIL_DISABLED') and os.environ.get('PYTHON_GIL') != '1':
        assert not initial_gil, 'A workload import unexpectedly enabled the GIL'
    rng = np.random.default_rng(20261221)
    v = np.linspace(-4., 4., 96) + .017
    x = np.linspace(-3., 3., 256)
    y = np.linspace(-3., 3., 256)
    amp = 1. + .2 * np.cos(x[None, :]) * np.cos(y[:, None])
    profile = gaussian1d(v, 1., .2, 1.2)
    cube = profile[:, None, None] * amp + rng.normal(0., .03, (96, 256, 256))
    for array in [cube, v, x, y]:
        array.flags.writeable = False
    original_hash = hashlib.sha256(cube.tobytes()).hexdigest()
    if args.workload == 'cube':
        tasks = [(cube[:, start:start+32], v, x, y[start:start+32], initial_gil)
                 for start in range(0, 256, 32)]
        function = analyze_tile
    else:
        spectra = cube[:, ::16, ::16].reshape(96, -1).T.copy()
        spectra.flags.writeable = False
        tasks = [(spectra[start:start+32], v, initial_gil)
                 for start in range(0, len(spectra), 32)]
        function = fit_spectra
    # Full-array reference comparisons are outside the timed sections.
    reference = [function(task) for task in tasks]
    times = []
    pool = None
    if args.backend == 'threads':
        pool = ThreadPoolExecutor(max_workers=args.workers)
    elif args.backend == 'processes':
        pool = ProcessPoolExecutor(max_workers=args.workers,
                                   mp_context=multiprocessing.get_context('spawn'))
    try:
        for _ in range(args.runs):
            start = time.perf_counter()
            actual = (list(map(function, tasks)) if pool is None
                      else list(pool.map(function, tasks)))
            times.append(time.perf_counter()-start)
            for expected, result in zip(reference, actual):
                assert expected.dtype == result.dtype
                np.testing.assert_array_equal(result, expected)
    finally:
        if pool is not None:
            pool.shutdown()
    assert hashlib.sha256(cube.tobytes()).hexdigest() == original_hash
    assert gil_enabled() == initial_gil
    joined = np.concatenate(actual, axis=1 if args.workload == 'cube' else 0)
    if args.output_arrays:
        np.save(args.output_arrays, joined)
    result = dict(python=platform.python_version(), version=sys.version,
                  free_threaded_build=bool(sysconfig.get_config_var('Py_GIL_DISABLED')),
                  gil_before_work=initial_gil, gil_after_work=gil_enabled(),
                  workload=args.workload, backend=args.backend, workers=args.workers,
                  cube_shape=list(cube.shape), tasks=len(tasks),
                  fits=256 if args.workload == 'least_squares' else 0,
                  first_s=times[0], warm_s=times[1:],
                  checksum=float(np.nansum(joined)), output_dtype=str(joined.dtype),
                  peak_parent_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  cpu_count=os.cpu_count(), input_unchanged=True,
                  matches_serial_reference=True, executable=sys.executable)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
