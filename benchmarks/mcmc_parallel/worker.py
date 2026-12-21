"""Benchmark complete, independent MCMC fits through the public API."""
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

# ruff: noqa: E402
SOURCE = Path(os.environ['PLOTASTRO_BENCH_SOURCE'])
sys.path.insert(0, str(SOURCE))
import numpy as np
from plotastrodata.fitting_utils import EmceeCorner, gaussian1d


def gil_enabled():
    return getattr(sys, '_is_gil_enabled', lambda: True)()


def run_fit(task):
    case, sampler, nsteps, ncores, expected_gil = task
    assert gil_enabled() == expected_gil
    x = np.linspace(-4., 4., 129)
    center = -.7 + .2 * case
    truth = [1. + .04 * case, center, 1.4 + .03 * case]
    y = gaussian1d(x, *truth) + np.random.default_rng(20261221 + case).normal(0., .03, len(x))
    x.flags.writeable = y.flags.writeable = False
    original = hashlib.sha256(y.tobytes()).hexdigest()
    fitter = EmceeCorner(bounds=[[.2, 2.], [center - 1.2, center + 1.2], [.4, 3.]],
                         model=gaussian1d, xdata=x, ydata=y, sigma=.03,
                         progressbar=False)
    fitter.fit(nsteps=nsteps, nburnin=nsteps // 4, nwalkersperdim=4,
               ntemps=3 if sampler == 'ptemcee' else 1,
               ncores=ncores, seed=1700 + case)
    assert gil_enabled() == expected_gil
    assert hashlib.sha256(y.tobytes()).hexdigest() == original
    arrays = {name: getattr(fitter, name) for name in
              ['samples', 'lnp', 'popt', 'plow', 'pmid', 'phigh']}
    assert arrays['samples'].shape == (nsteps - nsteps // 4, 12, 3)
    for value in arrays.values():
        assert value.dtype == np.dtype(float)
        assert np.all(np.isfinite(value))
    assert np.all(arrays['samples'] > fitter.bounds[:, 0])
    assert np.all(arrays['samples'] < fitter.bounds[:, 1])
    return {'arrays': arrays, 'pid': os.getpid(), 'gil': gil_enabled(),
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def compare(expected, actual):
    for reference, result in zip(expected, actual):
        for name, value in reference['arrays'].items():
            np.testing.assert_array_equal(result['arrays'][name], value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sampler', choices=['emcee', 'ptemcee'])
    parser.add_argument('backend', choices=['serial', 'threads', 'processes', 'likelihood_processes'])
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--fits', type=int, default=8)
    parser.add_argument('--nsteps', type=int, default=256)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--arrays', type=Path)
    args = parser.parse_args()
    expected_gil = gil_enabled()
    free_threaded = bool(sysconfig.get_config_var('Py_GIL_DISABLED'))
    if free_threaded and os.environ.get('PYTHON_GIL') != '1':
        assert not expected_gil, 'Imports unexpectedly enabled the GIL'
    tasks = [(case, args.sampler, args.nsteps, 1, expected_gil) for case in range(args.fits)]
    # Exact reference and validation are outside timed sections.
    reference = list(map(run_fit, tasks))
    if args.backend == 'likelihood_processes':
        tasks = [(case, args.sampler, args.nsteps, args.workers, expected_gil)
                 for case in range(args.fits)]
    pool = None
    if args.backend == 'threads':
        pool = ThreadPoolExecutor(max_workers=args.workers)
    elif args.backend == 'processes':
        pool = ProcessPoolExecutor(max_workers=args.workers,
                                   mp_context=multiprocessing.get_context('spawn'))
    times, peaks = [], {}
    try:
        for _ in range(args.runs):
            start = time.perf_counter()
            actual = list(map(run_fit, tasks)) if pool is None else list(pool.map(run_fit, tasks))
            times.append(time.perf_counter() - start)
            compare(reference, actual)
            for result in actual:
                peaks[result['pid']] = max(peaks.get(result['pid'], 0), result['peak_rss_bytes'])
    finally:
        if pool is not None:
            pool.shutdown()
    if args.arrays:
        np.savez(args.arrays, **{f'fit{case}_{name}': value
                                for case, result in enumerate(actual)
                                for name, value in result['arrays'].items()})
    assert gil_enabled() == expected_gil
    parent_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    parent_pid = os.getpid()
    child_peaks = {pid: peak for pid, peak in peaks.items() if pid != parent_pid}
    output_bytes = sum(a.nbytes for result in actual for a in result['arrays'].values())
    print(json.dumps(dict(python=platform.python_version(), version=sys.version,
                          free_threaded_build=free_threaded, gil_before=expected_gil,
                          gil_after=gil_enabled(), sampler=args.sampler, backend=args.backend,
                          workers=args.workers, fits=args.fits, nsteps=args.nsteps,
                          nwalkers=12, ntemps=3 if args.sampler == 'ptemcee' else 1,
                          channels=129, first_s=times[0], warm_s=times[1:],
                          peak_parent_rss_bytes=parent_rss,
                          worker_peak_rss_bytes=child_peaks,
                          parent_plus_worker_peaks_bytes=parent_rss + sum(child_peaks.values())
                          if args.backend != 'likelihood_processes' else None,
                          note_rss='Sum of process high-water RSS; not simultaneous physical memory.',
                          returned_array_bytes=output_bytes, matches_serial_exactly=True,
                          input_unchanged=True, cpu_count=os.cpu_count())))


if __name__ == '__main__':
    main()
