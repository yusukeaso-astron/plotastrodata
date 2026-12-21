"""Independent bounds, progress and randomness for concurrent MCMC fits."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import pickle
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from plotastrodata import fitting_utils as fitting


def normal_likelihood(parameters, center, scale):
    return -.5 * np.sum(((parameters - center) / scale)**2)


def run_fit(case, pt=False, ncores=1, barrier=None, progress=False):
    bounds = np.array([[-4., -2.], [-2., 0.]]) + case * 9
    center = np.mean(bounds, axis=1)
    fitter = fitting.EmceeCorner(
        bounds, logl=partial(normal_likelihood, center=center, scale=.3),
        progressbar=progress)
    if barrier is not None:
        barrier.wait(timeout=20)
    fitter.fit(nwalkersperdim=4, nsteps=40, nburnin=10,
               ntemps=3 if pt else 1, pt=pt, ncores=ncores,
               seed=np.int64(1200 + case))
    assert fitter.samples.shape == (30, 8, 2)
    assert np.all(fitter.samples > bounds[:, 0])
    assert np.all(fitter.samples < bounds[:, 1])
    return (fitter.samples, fitter.lnp, fitter.popt, fitter.plow,
            fitter.pmid, fitter.phigh)


def assert_same(left, right):
    for a, b in zip(left, right):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('pt', [False, True])
def test_concurrent_fits_match_seeded_serial_results(pt):
    expected = [run_fit(case, pt=pt) for case in range(3)]
    barrier = threading.Barrier(3)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run_fit, case, pt=pt, barrier=barrier)
                   for case in range(3)]
        actual = [future.result(timeout=60) for future in futures]
    for serial, concurrent in zip(expected, actual):
        assert_same(serial, concurrent)


@pytest.mark.parametrize('pt', [False, True])
def test_spawned_likelihood_workers_match_serial(pt):
    assert_same(run_fit(0, pt=pt), run_fit(0, pt=pt, ncores=2))


def test_bounds_and_percentiles_are_owned_by_each_fitter():
    bounds = np.array([[-2., 2.], [-3., 3.]])
    percent = [16, 84]
    first = fitting.EmceeCorner(bounds, logl=normal_likelihood, percent=percent)
    second = fitting.EmceeCorner([[10., 12.], [20., 24.]], logl=normal_likelihood)
    bounds[:] = 100
    percent[:] = [1, 99]
    np.testing.assert_array_equal(first.bounds, [[-2., 2.], [-3., 3.]])
    assert first.percent == [16, 84]
    assert first.logp(np.zeros(2)) == 0.
    assert second.logp(np.zeros(2)) == -np.inf
    assert first.logp(np.array([11., 22.])) == -np.inf
    assert second.logp(np.array([11., 22.])) == 0.
    # Bound callbacks carry only their own bounds, including across spawn.
    restored = pickle.loads(pickle.dumps(first.logp))
    assert restored(np.zeros(2)) == 0.


def test_standalone_prior_uses_explicit_bounds():
    bounds = [[-1., 1.], [-2., 2.]]
    for parameters, expected in [(np.zeros(2), 0.),
                                  (np.array([-1., 0.]), -np.inf),
                                  (np.array([0., 2.]), -np.inf)]:
        result = fitting.logp(parameters, bounds)
        assert type(result) is float
        assert result == expected
    with pytest.raises(TypeError, match='bounds'):
        fitting.logp(np.zeros(2))


@pytest.mark.parametrize('pt', [False, True])
@pytest.mark.parametrize('seed', [None, 1200])
def test_fits_leave_numpy_global_random_state_unchanged(pt, seed):
    original = np.random.get_state()
    fitter = fitting.EmceeCorner([[-2., 2.], [-2., 2.]],
                                 logl=partial(normal_likelihood, center=0., scale=1.))
    fitter.fit(nsteps=20, nburnin=5, nwalkersperdim=4,
               ntemps=3 if pt else 1, pt=pt, seed=seed)
    current = np.random.get_state()
    assert original[0] == current[0]
    np.testing.assert_array_equal(original[1], current[1])
    assert original[2:] == current[2:]


@pytest.mark.parametrize('pt', [False, True])
@pytest.mark.parametrize('ntry', [1, 2])
def test_reseeding_repeats_fit_and_different_seeds_change_chain(pt, ntry):
    fitter = fitting.EmceeCorner([[-2., 2.], [-2., 2.]],
                                 logl=partial(normal_likelihood, center=0., scale=1.))
    options = dict(nsteps=20, nburnin=5, nwalkersperdim=4,
                   ntemps=3 if pt else 1, pt=pt, ntry=ntry)
    fitter.fit(**options, seed=42)
    first = fitter.samples.copy()
    fitter.fit(**options, seed=42)
    np.testing.assert_array_equal(first, fitter.samples)
    fitter.fit(**options, seed=43)
    assert not np.array_equal(first, fitter.samples)


@pytest.mark.parametrize('seed', [-1, 2**32, True, 1., np.array(1), np.inf])
def test_invalid_seed(seed):
    fitter = fitting.EmceeCorner([[-2., 2.]], logl=lambda p: -p[0]**2)
    with pytest.raises(ValueError):
        fitter.fit(nsteps=10, nburnin=1, seed=seed)


@pytest.fixture
def bars(monkeypatch):
    created = []
    lock = threading.Lock()

    class RecordingBar:
        def __init__(self, total):
            self.total = total
            self.count = 0
            self.closed = 0
            self.owner = threading.get_ident()
            with lock:
                created.append(self)

        def set_description(self, description):
            self.description = description

        def update(self, count):
            assert threading.get_ident() == self.owner
            self.count += count

        def close(self):
            assert threading.get_ident() == self.owner
            self.closed += 1

    importer = fitting._import_fitting_package

    def with_recording_bar(name):
        if name == 'tqdm':
            return SimpleNamespace(tqdm=RecordingBar)
        return importer(name)

    monkeypatch.setattr(fitting, '_import_fitting_package', with_recording_bar)
    return created


@pytest.mark.parametrize('pt', [False, True])
def test_concurrent_progress_is_owned_and_closed(pt, bars):
    barrier = threading.Barrier(3)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run_fit, case, pt=pt, barrier=barrier,
                               progress=(case != 1)) for case in range(3)]
        for future in futures:
            future.result(timeout=60)
    assert len(bars) == 2
    assert len({bar.owner for bar in bars}) == 2
    assert all(bar.total == bar.count == 40 and bar.closed == 1 for bar in bars)


@pytest.mark.parametrize('pt', [False, True])
def test_progress_stays_in_parent_with_spawned_workers(pt, bars):
    run_fit(0, pt=pt, ncores=2, progress=True)
    assert len(bars) == 1
    assert bars[0].count == bars[0].total == 40
    assert bars[0].closed == 1


def test_progress_closed_when_sampling_fails(monkeypatch, bars):
    fitter = fitting.EmceeCorner([[-2., 2.]], logl=lambda p: -p[0]**2,
                                 progressbar=True)

    def fail(**kwargs):
        raise RuntimeError('sampler failed')

    monkeypatch.setattr(fitter, '_run_sampler', fail)
    with pytest.raises(RuntimeError, match='sampler failed'):
        fitter.fit(nsteps=10, nburnin=1)
    assert len(bars) == 1 and bars[0].closed == 1


@pytest.mark.parametrize('pt', [False, True])
def test_unpickleable_callbacks_rejected_for_both_samplers(pt):
    fitter = fitting.EmceeCorner([[-2., 2.]], logl=lambda p: -p[0]**2)
    with pytest.raises(TypeError, match='pickleable'):
        fitter.fit(nsteps=10, nburnin=1, ncores=2, pt=pt)


@pytest.mark.parametrize('pt', [False, True])
def test_seeded_chain_matches_reference_sampler(pt):
    bounds = np.array([[-2., 2.], [-3., 3.]])
    likelihood = partial(normal_likelihood, center=0., scale=1.)
    random = np.random.RandomState(42)
    shape = (3 if pt else 1, 8, 2)
    initial = random.rand(*shape) * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]

    def prior(parameters):
        return 0. if np.all((parameters > bounds[:, 0]) & (parameters < bounds[:, 1])) else -np.inf

    if pt:
        from plotastrodata._ptemcee_compat import _PTSampler

        reference = _PTSampler(nwalkers=8, dim=2, ntemps=3,
                               logl=likelihood, logp=prior, random=random)
        reference.run_mcmc(initial, iterations=20)
        expected = np.swapaxes(reference.chain[0], 0, 1)[5:]
    else:
        import emcee

        reference = emcee.EnsembleSampler(8, 2, lambda p: prior(p) + likelihood(p))
        reference.random_state = random.get_state()
        reference.run_mcmc(initial[0], 20)
        expected = reference.get_chain(discard=5)
    fitter = fitting.EmceeCorner(bounds, logl=likelihood)
    fitter.fit(nwalkersperdim=4, nsteps=20, nburnin=5, seed=42,
               ntemps=3 if pt else 1, pt=pt)
    np.testing.assert_array_equal(fitter.samples, expected)


@pytest.mark.parametrize('pt', [False, True])
def test_concurrent_fits_with_spawned_likelihood_workers(pt):
    expected = [run_fit(case, pt=pt) for case in range(2)]
    barrier = threading.Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_fit, case, pt=pt, ncores=2, barrier=barrier)
                   for case in range(2)]
        for serial, future in zip(expected, futures):
            assert_same(serial, future.result(timeout=60))


def test_concurrent_gaussian_convenience_fits():
    x = np.linspace(-4., 4., 33)

    def fit(case):
        y = fitting.gaussian1d(x, 1. + case * .3, -1. + 2 * case, 1.5)
        return fitting.gaussfit1d(x, y, sigma=np.longdouble(.05),
                                 nsteps=40, nburnin=10, nwalkersperdim=4,
                                 seed=400 + case)

    expected = [fit(case) for case in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = list(pool.map(fit, range(2)))
    for serial, concurrent in zip(expected, actual):
        np.testing.assert_array_equal(serial['popt'], concurrent['popt'])
        np.testing.assert_array_equal(serial['perr'], concurrent['perr'])
        assert isinstance(concurrent['sigma'], np.longdouble)
        assert concurrent['sigma'] == serial['sigma']
