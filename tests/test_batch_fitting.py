"""Batch API contracts using real emcee and parallel-tempered fits."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gc
import os
from pathlib import Path
import sys
import threading
import weakref

import numpy as np
import pytest

from plotastrodata.fitting_utils import EmceeCorner, MCMCBatch, MCMCResult, MCMCTask


OPTIONS = dict(nsteps=24, nburnin=6, nwalkersperdim=4)


def likelihood(parameters, center, expected_gil):
    assert getattr(sys, '_is_gil_enabled', lambda: True)() == expected_gil
    return -.5 * np.sum(((parameters - center) / .4)**2)


def make_task(case=0, **kwargs):
    bounds = np.array([[-4., -2.], [-2., 0.]]) + case * 9
    return MCMCTask(bounds, logl=partial(
        likelihood, center=np.mean(bounds, axis=1),
        expected_gil=getattr(sys, '_is_gil_enabled', lambda: True)()), **kwargs)


def check_reference(task, result, common):
    assert isinstance(result, MCMCResult) and type(result.seed) is int
    fitter = EmceeCorner(task.bounds, logl=task.logl, model=task.model,
                         xdata=task.xdata, ydata=task.ydata, sigma=task.sigma,
                         percent=task.percent)
    fitter.fit(**{**common, **task.fit_options, 'seed': result.seed})
    for name in ['bounds', 'popt', 'plow', 'pmid', 'phigh', 'samples', 'lnp']:
        actual, expected = getattr(result, name), getattr(fitter, name)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype


@pytest.mark.parametrize('backend', ['serial', 'thread', 'process'])
@pytest.mark.parametrize('pt', [False, True])
def test_order_seeds_overrides_and_repeated_batches(backend, pt):
    common = dict(OPTIONS, pt=pt, ntemps=3 if pt else 1)
    tasks = [make_task(0, fit_options={'nsteps': 40}),
             make_task(1, seed=np.int64(123)),
             make_task(2, fit_options={'nsteps': 16})]
    with MCMCBatch(backend, max_workers=2) as batch:
        first = batch.fit(iter(tasks), seed=np.int64(987), **common)
        second = batch.fit(tasks, seed=987, **common)
    assert len(first) == 3
    assert first[1].seed == 123
    for task, a, b in zip(tasks, first, second):
        check_reference(task, a, common)
        assert a.seed == b.seed
        np.testing.assert_array_equal(a.samples, b.samples)
    assert [len(r.samples) for r in first] == [34, 18, 10]
    assert batch.closed is True


@pytest.mark.parametrize('backend', ['serial', 'thread', 'process'])
def test_summary_results_preserve_parameters(backend):
    task = make_task(seed=9)
    with MCMCBatch(backend, max_workers=1, keep_samples=False) as batch:
        result = batch.fit([task], **OPTIONS)[0]
    assert result.samples is None and result.lnp is None
    fitter = EmceeCorner(task.bounds, logl=task.logl)
    fitter.fit(seed=9, **OPTIONS)
    for name in ['popt', 'plow', 'pmid', 'phigh']:
        np.testing.assert_array_equal(getattr(result, name), getattr(fitter, name))
        assert getattr(result, name).dtype == getattr(fitter, name).dtype
    # Pickle may reconstruct an array over a small buffer. What matters is
    # that summary parameters do not retain the original full chain.
    storage = result.popt
    while isinstance(storage, np.ndarray) and storage.base is not None:
        storage = storage.base
    retained_bytes = (storage.nbytes if isinstance(storage, np.ndarray)
                      else memoryview(storage).nbytes)
    assert retained_bytes == result.popt.nbytes


def array_owner(array):
    """Follow NumPy and pickle-buffer views to their retained storage."""
    while True:
        if isinstance(array, np.ndarray) and array.base is not None:
            array = array.base
        elif isinstance(array, memoryview):
            array = array.obj
        else:
            return array


@pytest.mark.parametrize('backend', ['serial', 'thread', 'process'])
@pytest.mark.parametrize('pt', [False, True])
@pytest.mark.parametrize('nburnin', [0, 6])
def test_full_results_retain_only_returned_samples(backend, pt, nburnin):
    task = make_task(seed=9)
    options = dict(OPTIONS, pt=pt, ntemps=3 if pt else 1, nburnin=nburnin)
    with MCMCBatch(backend, max_workers=1) as batch:
        result = batch.fit([task], **options)[0]
    check_reference(task, result, options)
    assert result.samples.shape == (24-nburnin, 8, 2)
    assert result.lnp.shape == (24-nburnin, 8)
    for name in ['samples', 'lnp', 'popt']:
        array = getattr(result, name)
        assert memoryview(array_owner(array)).nbytes == array.nbytes
        assert array.flags.writeable
    assert not np.shares_memory(result.samples, result.popt)


@pytest.mark.parametrize('dtype', [np.float32, np.longdouble])
def test_full_result_detachment_preserves_dtype_and_releases_sampler(monkeypatch, dtype):
    from plotastrodata import fitting_utils

    owners = []

    class Fitter:
        def __init__(self, **kwargs):
            self.bounds = np.array([[0, 1], [0, 1]], dtype=dtype)

        def fit(self, **kwargs):
            chain = np.arange(3*8*24*2, dtype=dtype).reshape(3, 8, 24, 2).copy()
            logp = np.arange(3*8*24, dtype=dtype).reshape(3, 8, 24).copy()
            owners.extend([weakref.ref(chain), weakref.ref(logp)])
            self.samples = chain[0, :, 6:, :].swapaxes(0, 1)
            self.lnp = logp[0, :, 6:].T
            # The best point may be in burn-in: preserve it independently.
            self.popt = chain[0, 0, 0]
            self.plow, self.pmid, self.phigh = np.percentile(
                self.samples.reshape(-1, 2), [16, 50, 84], axis=0)

    monkeypatch.setattr(fitting_utils, 'EmceeCorner', Fitter)
    result = fitting_utils._run_mcmc_task({}, {'seed': 9}, True)
    gc.collect()
    assert all(owner() is None for owner in owners)
    expected = np.arange(3*8*24*2, dtype=dtype).reshape(3, 8, 24, 2)
    np.testing.assert_array_equal(result.samples, expected[0, :, 6:].swapaxes(0, 1))
    np.testing.assert_array_equal(result.lnp, np.arange(3*8*24, dtype=dtype)
                                  .reshape(3, 8, 24)[0, :, 6:].T)
    np.testing.assert_array_equal(result.popt, expected[0, 0, 0])
    assert result.samples.dtype == result.lnp.dtype == result.popt.dtype == dtype


def record_identity(parameters, filename):
    path = Path(filename)
    if not path.exists():
        path.write_text(f'{os.getpid()}:{threading.get_ident()}')
    return -.5 * np.sum(parameters**2)


def fail_likelihood(parameters):
    raise ValueError('deliberate likelihood failure')


@pytest.mark.parametrize('backend', ['serial', 'thread', 'process'])
def test_worker_reuse_after_task_failure(backend, tmp_path):
    first, second = tmp_path/'first.txt', tmp_path/'second.txt'
    with MCMCBatch(backend, max_workers=1) as batch:
        task = MCMCTask([[-2., 2.]], logl=partial(record_identity, filename=first), seed=7)
        batch.fit([task], **OPTIONS)
        bad = MCMCTask([[-2., 2.]], logl=fail_likelihood)
        with pytest.raises(ValueError, match='deliberate likelihood failure') as caught:
            batch.fit([bad], **OPTIONS)
        assert any('task index 0' in note for note in caught.value.__notes__)
        task = MCMCTask([[-2., 2.]], logl=partial(record_identity, filename=second), seed=7)
        batch.fit([task], **OPTIONS)
        assert not batch.closed
    assert first.read_text() == second.read_text()


@pytest.mark.parametrize('backend', ['serial', 'thread', 'process'])
def test_private_batch_rng_and_replay_seed(backend):
    original = np.random.get_state()
    task = make_task()
    with MCMCBatch(backend, max_workers=1) as batch:
        result = batch.fit([task], **OPTIONS)[0]
        replay = batch.fit([make_task(seed=result.seed)], seed=123, **OPTIONS)[0]
    np.testing.assert_array_equal(result.samples, replay.samples)
    current = np.random.get_state()
    assert original[0] == current[0] and original[2:] == current[2:]
    np.testing.assert_array_equal(original[1], current[1])


@pytest.mark.parametrize('ncores', [2, 0, True, np.array(1)])
def test_no_nested_likelihood_pools(ncores):
    with MCMCBatch('serial') as batch:
        with pytest.raises(ValueError):
            batch.fit([make_task()], ncores=ncores, **OPTIONS)
        with pytest.raises(ValueError):
            batch.fit([make_task(fit_options={'ncores': ncores})], **OPTIONS)


@pytest.mark.parametrize('value', [0, -1, True, 2., np.array(2)])
def test_invalid_worker_counts(value):
    with pytest.raises(ValueError):
        MCMCBatch(max_workers=value)


@pytest.mark.parametrize('value', [-1, 2**32, True, 2., np.array(2)])
def test_invalid_batch_and_task_seeds(value):
    with MCMCBatch('serial') as batch:
        with pytest.raises(ValueError):
            batch.fit([make_task()], seed=value, **OPTIONS)
        with pytest.raises(ValueError):
            batch.fit([make_task(seed=value)], **OPTIONS)


def test_empty_lazy_lifecycle_and_scalar_types(monkeypatch):
    import concurrent.futures

    def unexpected_pool(**kwargs):
        raise AssertionError('empty batches must not create a pool')

    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', unexpected_pool)
    batch = MCMCBatch(max_workers=np.int64(2))
    assert type(batch.max_workers) is int and batch.max_workers == 2
    assert type(batch.closed) is bool and not batch.closed
    assert batch.backend == 'process' and batch.keep_samples is True
    with batch as entered:
        assert entered is batch
        assert batch.fit([]) == []
    batch.close()
    assert batch.closed
    with pytest.raises(RuntimeError, match='closed'):
        batch.fit([])
    with pytest.raises(RuntimeError, match='closed'):
        batch.__enter__()


def test_preflight_rejects_bad_process_callback_before_any_work(tmp_path):
    record = tmp_path/'started.txt'
    valid = MCMCTask([[-2., 2.]], logl=partial(record_identity, filename=record))
    unpickleable = MCMCTask([[-2., 2.]], logl=lambda p: -p[0]**2)
    with MCMCBatch(max_workers=1) as batch:
        with pytest.raises(TypeError, match='pickleable') as caught:
            batch.fit([valid, unpickleable], **OPTIONS)
        assert any('task index 1' in note for note in caught.value.__notes__)
    assert not record.exists()


def test_option_validation_and_task_types():
    with MCMCBatch('serial') as batch:
        with pytest.raises(TypeError):
            batch.fit([make_task()], unknown_option=1)
        with pytest.raises(TypeError, match='MCMCTask'):
            batch.fit([{}], **OPTIONS)
        with pytest.raises(ValueError, match='MCMCTask.seed'):
            batch.fit([make_task(fit_options={'seed': 2})], **OPTIONS)
    with pytest.raises(ValueError, match='backend'):
        MCMCBatch('unknown')
    with pytest.raises(TypeError, match='keep_samples'):
        MCMCBatch(keep_samples=1)


@pytest.mark.parametrize('backend', ['thread', 'process'])
def test_savechain_paths_and_reused_pool_cwd(backend, tmp_path, monkeypatch):
    folders = [tmp_path/'one', tmp_path/'two']
    for folder in folders:
        folder.mkdir()
    with MCMCBatch(backend, max_workers=1) as batch:
        for folder in folders:
            monkeypatch.chdir(folder)
            result = batch.fit([make_task(seed=42)], savechain='chain', **OPTIONS)[0]
            np.testing.assert_array_equal(np.load(folder/'chain.npy'), result.samples)


def test_duplicate_output_paths_rejected_before_dispatch(tmp_path):
    filename = str(tmp_path/'chain')
    tasks = [make_task(fit_options={'savechain': filename}),
             make_task(fit_options={'savechain': filename + '.npy'})]
    with MCMCBatch(max_workers=1) as batch:
        with pytest.raises(ValueError, match='distinct'):
            batch.fit(tasks, **OPTIONS)
    assert not (tmp_path/'chain.npy').exists()


def test_simultaneous_operations_rejected_and_resources_remain_usable():
    started, release = threading.Event(), threading.Event()

    def waiting_likelihood(parameters):
        started.set()
        assert release.wait(timeout=10)
        return -.5 * np.sum(parameters**2)

    with MCMCBatch('serial') as batch, ThreadPoolExecutor(max_workers=1) as caller:
        future = caller.submit(batch.fit, [MCMCTask([[-2., 2.]], logl=waiting_likelihood)],
                               **OPTIONS)
        try:
            assert started.wait(timeout=10)
            with pytest.raises(RuntimeError, match='already running'):
                batch.fit([])
            with pytest.raises(RuntimeError, match='already running'):
                batch.close()
        finally:
            release.set()
        assert len(future.result(timeout=20)) == 1
        assert batch.fit([]) == []


def float32_model(x, amplitude):
    assert x.dtype == np.dtype(np.float32)
    return amplitude * x


@pytest.mark.parametrize('backend', ['serial', 'thread', 'process'])
def test_array_inputs_keep_dtypes_and_are_not_modified(backend):
    x = np.linspace(-1., 1., 17, dtype=np.float32)
    y = 1.5 * x
    sigma = np.array(.1, dtype=np.longdouble)
    originals = [a.copy() for a in [x, y, sigma]]
    x.flags.writeable = y.flags.writeable = sigma.flags.writeable = False
    task = MCMCTask([[.5, 2.5]], model=float32_model, xdata=x, ydata=y, sigma=sigma, seed=42)
    with MCMCBatch(backend, max_workers=1) as batch:
        result = batch.fit([task], **OPTIONS)[0]
    check_reference(task, result, OPTIONS)
    for actual, expected in zip([x, y, sigma], originals):
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype and not actual.flags.writeable


def test_context_exception_shuts_down_real_threads():
    threads = set()

    def recording_likelihood(parameters):
        threads.add(threading.current_thread())
        return -.5 * np.sum(parameters**2)

    batch = MCMCBatch('thread', max_workers=1)
    with pytest.raises(RuntimeError, match='caller failed'):
        with batch:
            batch.fit([MCMCTask([[-2., 2.]], logl=recording_likelihood)], **OPTIONS)
            raise RuntimeError('caller failed')
    assert batch.closed and threads
    assert all(not thread.is_alive() for thread in threads)
    batch.close()


def test_mixed_samplers_and_percentile_options_in_one_pool():
    tasks = [make_task(0, fit_options={'ntemps': 3}),
             make_task(1, percent=(25, 75))]
    with MCMCBatch(max_workers=2) as batch:
        results = batch.fit(tasks, seed=31, **OPTIONS)
    for task, result in zip(tasks, results):
        check_reference(task, result, OPTIONS)
