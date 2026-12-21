"""Benchmark the public MCMCBatch adapter, including lifecycle and result modes."""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import resource
import sys
import sysconfig
import threading
import time

# ruff: noqa: E402
SOURCE = Path(os.environ['PLOTASTRO_BENCH_SOURCE'])
sys.path.insert(0, str(SOURCE))
import numpy as np
from plotastrodata.fitting_utils import MCMCBatch, MCMCTask, gaussian1d

ARRAY_FIELDS = ('bounds', 'popt', 'plow', 'pmid', 'phigh', 'samples', 'lnp')


def gil_enabled():
    return getattr(sys, '_is_gil_enabled', lambda: True)()


def probe_worker(delay):
    # Instrumentation only, submitted after the public fit call has returned.
    time.sleep(delay)
    return dict(pid=os.getpid(), thread=threading.get_ident(), gil=gil_enabled(),
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def probes(batch, backend, workers):
    if backend == 'serial':
        return [probe_worker(0)]
    # The executor is inspected solely for identity/GIL/RSS, never to fit tasks.
    executor = batch._executor
    results = [executor.submit(probe_worker, .02) for _ in range(workers)]
    return [future.result() for future in results]


def retained_array_bytes(results):
    roots = {}
    for result in results:
        for name in ARRAY_FIELDS:
            array = getattr(result, name)
            if array is None:
                continue
            root = array
            while True:
                if isinstance(root, np.ndarray) and root.base is not None:
                    root = root.base
                elif isinstance(root, memoryview):
                    root = root.obj
                else:
                    break
            roots[id(root)] = memoryview(root).nbytes
    return sum(roots.values())


def compare(reference, actual, keep_samples):
    assert len(reference) == len(actual)
    for expected, result in zip(reference, actual):
        assert type(result.seed) is int and result.seed == expected.seed
        for name in ARRAY_FIELDS:
            value, wanted = getattr(result, name), getattr(expected, name)
            if name in ('samples', 'lnp') and not keep_samples:
                assert value is None and wanted is None
            else:
                np.testing.assert_array_equal(value, wanted)
                assert value.dtype == wanted.dtype


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sampler', choices=['emcee', 'ptemcee'])
    parser.add_argument('backend', choices=['serial', 'thread', 'process'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--nsteps', type=int, default=256)
    parser.add_argument('--fits', type=int, default=8)
    parser.add_argument('--calls', type=int, default=3)
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--arrays', type=Path)
    args = parser.parse_args()
    keep = not args.summary
    expected_gil = gil_enabled()
    free_threaded = bool(sysconfig.get_config_var('Py_GIL_DISABLED'))
    if free_threaded and os.environ.get('PYTHON_GIL') != '1':
        assert not expected_gil, 'An import unexpectedly enabled the GIL'
    x = np.linspace(-4., 4., 129)
    x.flags.writeable = False
    tasks = []
    for case in range(args.fits):
        center = -.7 + .2 * case
        truth = [1. + .04 * case, center, 1.4 + .03 * case]
        y = gaussian1d(x, *truth) + np.random.default_rng(20261221 + case).normal(0., .03, len(x))
        y.flags.writeable = False
        tasks.append(MCMCTask(bounds=[[.2, 2.], [center - 1.2, center + 1.2], [.4, 3.]],
                              model=gaussian1d, xdata=x, ydata=y, sigma=.03))
    original_hashes = [hashlib.sha256(t.ydata.tobytes()).hexdigest() for t in tasks]
    options = dict(seed=20261221, nwalkersperdim=4, nsteps=args.nsteps,
                   nburnin=args.nsteps // 4, ncores=1,
                   ntemps=3 if args.sampler == 'ptemcee' else 1)
    with MCMCBatch('serial', keep_samples=keep) as serial:
        reference = serial.fit(tasks, **options)
    calls, creations, shutdowns, observations, identities = [], [], [], [], []
    peaks = {}
    batch = None
    try:
        for _ in range(args.calls):
            if batch is None:
                start = time.perf_counter()
                batch = MCMCBatch(args.backend, max_workers=args.workers, keep_samples=keep)
                creations.append(time.perf_counter()-start)
            start = time.perf_counter()
            actual = batch.fit(tasks, **options)
            calls.append(time.perf_counter()-start)
            assert not batch.closed
            # Outside timing: validate complete results, ownership, transport size.
            compare(reference, actual, keep)
            workers = probes(batch, args.backend, args.workers)
            assert all(r['gil'] == expected_gil for r in workers)
            identities.append(sorted({f"{r['pid']}:{r['thread']}" for r in workers}))
            for worker in workers:
                peaks[worker['pid']] = max(peaks.get(worker['pid'], 0), worker['peak_rss_bytes'])
            observations.append(dict(
                visible_array_bytes=sum(a.nbytes for r in actual for name in ARRAY_FIELDS
                                        if (a := getattr(r, name)) is not None),
                retained_array_bytes=retained_array_bytes(actual),
                pickled_result_bytes=len(pickle.dumps(actual, protocol=pickle.HIGHEST_PROTOCOL))))
            if args.fresh:
                start = time.perf_counter()
                batch.close()
                shutdowns.append(time.perf_counter()-start)
                assert batch.closed
                batch = None
    finally:
        if batch is not None:
            start = time.perf_counter()
            batch.close()
            shutdowns.append(time.perf_counter()-start)
            assert batch.closed
    assert gil_enabled() == expected_gil
    assert original_hashes == [hashlib.sha256(t.ydata.tobytes()).hexdigest() for t in tasks]
    if args.arrays:
        args.arrays.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.arrays, **{f'fit{i}_{name}': getattr(r, name)
                                for i, r in enumerate(actual) for name in ARRAY_FIELDS
                                if getattr(r, name) is not None})
    parent_pid = os.getpid()
    parent_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_peaks = {pid: value for pid, value in peaks.items() if pid != parent_pid}
    result = dict(python=platform.python_version(), version=sys.version,
                  free_threaded_build=free_threaded, gil_before=expected_gil,
                  gil_after=gil_enabled(), sampler=args.sampler, backend=args.backend,
                  workers=args.workers, fits=args.fits, nsteps=args.nsteps,
                  nwalkers=12, ntemps=3 if args.sampler == 'ptemcee' else 1,
                  channels=129, keep_samples=keep, reuse=not args.fresh,
                  calls_s=calls, creation_s=creations, shutdown_s=shutdowns,
                  lifecycle_sum_s=sum(calls)+sum(creations)+sum(shutdowns),
                  result_sizes=observations, worker_identities=identities,
                  worker_peak_rss_bytes=child_peaks, peak_parent_rss_bytes=parent_peak,
                  observed_rss_peak_sum_bytes=parent_peak+sum(child_peaks.values()),
                  seeds=[r.seed for r in actual], matches_serial_exactly=True,
                  input_unchanged=True, cpu_count=os.cpu_count())
    print(json.dumps(result))


if __name__ == '__main__':
    main()
