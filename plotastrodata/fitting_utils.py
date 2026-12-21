"""Fitting utilities with sampling and plotting dependencies loaded on demand."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from importlib import import_module
from types import ModuleType, TracebackType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from plotastrodata import _lazy_types as _types
from plotastrodata._lazy_exports import lazy_exports as _lazy_exports
from plotastrodata._type_utils import (
    FloatInput,
    FloatScalar,
    GaussianShape,
    IntegerScalar,
    RealSequence,
    _normalize_float,
)
from plotastrodata._validation_utils import _require_integer
from plotastrodata.matrix_utils import Mrot, dot2d

__getattr__ = _lazy_exports(
    __name__,
    other_utils=('close_figure',),
)

if TYPE_CHECKING:
    import emcee
    import ptemcee


def _import_fitting_package(name: str) -> ModuleType:
    """Import a selected dependency without masking broken installations."""
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        raise ImportError(f'This fitting feature requires {name}.') from exc


def _validate_mcmc_run(nwalkersperdim: IntegerScalar,
                       ntemps: IntegerScalar, nsteps: IntegerScalar,
                       nburnin: IntegerScalar, ntry: IntegerScalar,
                       ncores: IntegerScalar) -> None:
    """Check run lengths and resource counts before sampling setup."""
    _require_integer(nsteps, 'nsteps')
    _require_integer(nburnin, 'nburnin', minimum=0)
    if nburnin >= nsteps:
        raise ValueError('nburnin must satisfy 0 <= nburnin < nsteps.')
    for name, value in (('ntemps', ntemps), ('ntry', ntry), ('ncores', ncores)):
        _require_integer(value, name)
    _require_integer(nwalkersperdim, 'nwalkersperdim', minimum=2)


def _mcmc_seed(seed: IntegerScalar | None) -> int | None:
    """Validate a legacy sampler seed without touching global RNG state."""
    if seed is None:
        return None
    _require_integer(seed, 'seed', minimum=0)
    if seed >= 2**32:
        raise ValueError('seed must be between 0 and 2**32 - 1.')
    return int(seed)


def _gaussian_log_likelihood(x: np.ndarray, model: Callable,
                             xdata: np.ndarray | list[np.ndarray]
                             | tuple[np.ndarray, ...],
                             ydata: np.ndarray,
                             sigma: FloatInput | np.ndarray
                             ) -> FloatInput:
    """Evaluate the likelihood without normalizing intermediate scalars."""
    chi2 = np.sum((ydata - model(xdata, *x))**2 / sigma**2)
    return -0.5 * chi2


def _bounded_log_probability(x: np.ndarray, log_likelihood: Callable,
                             bounds: np.ndarray
                             ) -> FloatInput:
    """Combine prior and likelihood without converting callback results."""
    if np.all((bounds[:, 0] < x) & (x < bounds[:, 1])):
        return log_likelihood(x)
    return -np.inf


def logp(x: np.ndarray, bounds: np.ndarray | list[list[float]]) -> float:
    """Evaluate a bounded uniform log prior using explicit bounds.

    Args:
        x (np.ndarray): The fitting parameters.
        bounds (np.ndarray or list): Lower and upper bounds, shape (dim, 2).
            Bounds are required for standalone calls. An EmceeCorner
            instance binds its own bounds in ``fitter.logp(x)``.

    Returns:
        float: 0.0 if all parameters are strictly inside their bounds;
        negative infinity otherwise, including on a boundary.
    """
    bounds = np.asarray(bounds)
    if np.all((bounds[:, 0] < x) & (x < bounds[:, 1])):
        return 0.0
    else:
        return -np.inf


def _get_GR(samples: np.ndarray, nwalkers: int, ndata: int, dim: int
            ) -> np.ndarray:
    """Calculate the Gelman-Rubin statistics."""
    B = np.std(np.mean(samples, axis=0), axis=0)
    W = np.mean(np.std(samples, axis=0), axis=0)
    V = (len(samples) - 1) / len(samples) * W \
        + (nwalkers + 1) / (nwalkers - 1) * B
    d = ndata - dim - 1
    GR = np.sqrt((d + 3) / (d + 1) * V / W)
    return GR


def _check_GR(samples: np.ndarray, nwalkers: int, ndata: int, dim: int,
              i: int, ntry: int = 1, grcheck: bool = False) -> int:
    if not grcheck:
        return ntry

    GR = _get_GR(samples=samples, nwalkers=nwalkers, ndata=ndata, dim=dim)
    if np.max(GR) <= 1.25:
        return ntry

    if i == ntry:
        print(f'!!! Max GR >1.25 during {ntry:d} trials.!!!')
    return i


class EmceeCorner():
    """Run MCMC fitting and summarize posterior distributions.

    This class wraps ``emcee`` and ``ptemcee`` for simple
    bounded-parameter fitting. The likelihood can be supplied directly
    through ``logl``, or it can be constructed from ``model``,
    ``xdata``, ``ydata``, and ``sigma``. Parameters are sampled with a
    uniform prior inside ``bounds`` and zero prior probability outside
    them.

    After calling :meth:`fit`, the main results are stored as
    attributes:``samples`` for the post-burn-in chain, ``popt`` for the
    maximum-likelihood parameter set, and ``plow``, ``pmid``, and
    ``phigh`` for posterior percentiles. ``samples`` has the shape
    ``(steps, walkers, dimensions)``. The samples can be visualized with
    :meth:`plotcorner` and :meth:`plotchain`.

    Separate instances own their bounds, progress settings and MCMC random
    state and may be fitted concurrently when user callbacks are thread-safe.
    Do not run methods concurrently on the same instance or mutate callback
    data during a fit. Keep plotting on the main thread. Use ``fit(seed=...)``
    for reproducible sampling; ``np.random.seed`` does not control these fits.

    Args:
        bounds (np.ndarray or list): Parameter bounds with shape ``(dim, 2)``.
        logl (Callable, optional): Log-likelihood function. Defaults to None.
        model (Callable, optional): Model function used to construct a
            Gaussian log likelihood. Defaults to None.
        xdata (np.ndarray or list or tuple, optional): Independent data passed
            to ``model``. Defaults to None.
        ydata (np.ndarray, optional): Observed values compared with
            ``model(xdata, *params)``. Defaults to None.
        sigma (float or np.floating or np.ndarray, optional): Uncertainty used
            in the Gaussian likelihood. Defaults to 1.
        progressbar (bool, optional): Whether to show a progress bar.
            Defaults to False.
        percent (list, optional): Lower and upper posterior percentiles.
            Defaults to [16, 84].
    """
    def __init__(self, bounds: np.ndarray | list[list[float]],
                 logl: Callable | None = None,
                 model: Callable | None = None,
                 xdata: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...]
                 | None = None,
                 ydata: np.ndarray | None = None,
                 sigma: FloatInput | np.ndarray = 1,
                 progressbar: bool = False,
                 percent: list = [16, 84]) -> None:
        bounds_array = np.array(bounds, dtype=float, copy=True)
        if bounds_array.ndim != 2 or 2 not in bounds_array.shape:
            raise ValueError('bounds must have shape (dim, 2) or (2, dim).')
        if bounds_array.shape[1] != 2:
            bounds_array = np.transpose(bounds_array)
            print('bounds has been transposed because its shape is (2, dim).')
        if (not np.all(np.isfinite(bounds_array))
                or np.any(bounds_array[:, 0] >= bounds_array[:, 1])):
            raise ValueError('Each parameter bound must be finite'
                             ' with lower < upper.')
        if (len(percent) != 2 or not 0 <= percent[0] < percent[1] <= 100):
            raise ValueError('percent must contain two increasing values'
                             ' between 0 and 100.')
        if logl is None and (model is not None
                             and xdata is not None
                             and ydata is not None):
            logl = partial(_gaussian_log_likelihood, model=model,
                           xdata=xdata, ydata=ydata, sigma=sigma)
        if logl is None:
            raise ValueError('Provide logl, or provide model, xdata,'
                             ' and ydata together.')
        self.bounds = bounds_array
        self.dim = len(self.bounds)
        self.logl = logl
        self.logp = partial(logp, bounds=self.bounds)
        self.percent = list(percent)
        self.progressbar = bool(progressbar)
        # Both sampler APIs use the legacy RandomState protocol.
        self._random = np.random.RandomState()
        self.ndata = 10000 if xdata is None else len(xdata)

    def _get_pos0(self, ntemps: int, nwalkers: int, pt: bool) -> np.ndarray:
        """Create initial walker positions within parameter bounds."""
        lower = self.bounds[:, 0]
        upper = self.bounds[:, 1]
        width = upper - lower
        pos0 = self._random.rand(ntemps, nwalkers, self.dim) * width + lower
        return pos0 if pt else pos0[0]

    def _run_sampler(self, pos0: np.ndarray, pt: bool,
                     ncores: int, ntemps: int,
                     nsteps: int, nwalkers: int, progress: Any = None
                     ) -> ptemcee.Sampler | emcee.EnsembleSampler:
        """Create and run the sampler, then return it."""
        if ncores > 1:
            import pickle

            try:
                pickle.dumps(self.logl)
                pickle.dumps(self.logp)
            except (pickle.PicklingError, AttributeError, TypeError) as exc:
                raise TypeError('logl and model must be pickleable'
                                ' when ncores > 1. Define them'
                                ' at module scope instead of inside'
                                ' another function.') from exc
        if pt:
            _import_fitting_package("ptemcee")
            from plotastrodata._ptemcee_compat import _PTSampler

            sampler_cls = _PTSampler
            sampler_kwargs = {'ntemps': ntemps,
                              'nwalkers': nwalkers, 'dim': self.dim,
                              'logl': self.logl, 'logp': self.logp,
                              'random': self._random}
        else:
            emcee = _import_fitting_package("emcee")
            sampler_cls = emcee.EnsembleSampler
            sampler_kwargs = {'nwalkers': nwalkers, 'ndim': self.dim,
                              'log_prob_fn': _bounded_log_probability,
                              'args': (self.logl, self.bounds)}
        if ncores > 1:
            from multiprocessing import get_context

            # Spawn avoids forking a parent that may be running other fits.
            pool_context = get_context('spawn').Pool(ncores)
        else:
            pool_context = nullcontext(None)
        with pool_context as pool:
            sampler = sampler_cls(**sampler_kwargs, pool=pool)
            if not pt:
                sampler.random_state = self._random.get_state()
            try:
                for _ in sampler.sample(pos0, iterations=nsteps):
                    if progress is not None:
                        progress.update(1)
            finally:
                if not pt:
                    self._random.set_state(sampler.random_state)
        return sampler

    def _get_samples(self, sampler: Any, nburnin: int,
                     pt: bool) -> np.ndarray:
        """Extract post-burn-in samples from sampler chain."""
        if pt:
            chain = sampler.chain[0]  # walkers, steps, dim
            return np.swapaxes(chain, 0, 1)[nburnin:, :, :]  # steps, walkers, dim
        else:
            return sampler.get_chain(discard=nburnin)  # steps, walkers, dim

    def _get_lnp_popt(self, sampler: Any, pt: bool, nburnin: int,
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Get log probabilities and best-fit parameters from sampler.
        """
        if pt:
            lnp = np.swapaxes(sampler.logprobability[0], 0, 1)
            chain = np.swapaxes(sampler.chain[0], 0, 1)
        else:
            lnp = sampler.get_log_prob()  # steps, walkers
            chain = sampler.get_chain()  # steps, walkers, dim
        idx_best = np.unravel_index(np.argmax(lnp), lnp.shape)
        popt = chain[idx_best]
        lnp = lnp[nburnin:, :]
        return lnp, popt

    def _get_percentiles(self, samples: np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute summary statistics (percentiles) from MCMC samples.
        """
        s = samples.reshape(-1, self.dim)
        plow = np.percentile(s, self.percent[0], axis=0)
        pmid = np.percentile(s, 50, axis=0)
        phigh = np.percentile(s, self.percent[1], axis=0)
        return plow, pmid, phigh

    def fit(self, nwalkersperdim: IntegerScalar = 2,
            ntemps: IntegerScalar = 1, nsteps: IntegerScalar = 1000,
            nburnin: IntegerScalar = 500, ntry: IntegerScalar = 1,
            pos0: np.ndarray | None = None,
            savechain: str | None = None, ncores: IntegerScalar = 1,
            grcheck: bool = False, pt: bool = False, *,
            seed: IntegerScalar | None = None) -> None:
        """Perform MCMC fitting with emcee, or ptemcee for parallel tempering.

        The selected sampler is imported only when used. tqdm is required
        only when progressbar=True. Plot samples separately with plotcorner,
        which loads corner on demand.

        All run counts must be Python or NumPy integers; booleans and
        floating values (even integral ones) and arrays, including 0D, are
        rejected. nsteps, ntemps, ntry, and ncores must be positive;
        nwalkersperdim must be at least two. nburnin must satisfy
        0 <= nburnin < nsteps. Invalid counts raise ValueError.

        Each call creates an independent random stream for initial positions
        and sampler proposals. A fixed seed reproduces a fit independently of
        other fits or NumPy's global random state. Progress counts sampling
        iterations and is updated only by this fit's calling thread, including
        when likelihood evaluation uses worker processes.

        Args:
            nwalkersperdim (int or np.integer, optional): Number of walkers per
                dimension. Must be at least 2; smaller values raise
                ValueError. Defaults to 2.
            ntemps (int or np.integer, optional): Number of temperatures.
                Defaults to 1.
            nsteps (int or np.integer, optional): Number of steps, including
                the steps for burn-in. Defaults to 1000.
            nburnin (int or np.integer, optional): Number of burn-in steps.
                Defaults to 500.
            ntry (int or np.integer, optional): Number of trials for the
                Gelman-Rubin check. Defaults to 1.
            pos0 (np.ndarray, optional): Initial positions with shape
                (nwalkers, dim) for emcee, or (ntemps, nwalkers, dim) for
                ptemcee. Defaults to None.
            savechain (str, optional): File name of the chain in format
                of .npy. Existing files with the same name are
                overwritten by ``numpy.save``. Defaults to None.
            ncores (int or np.integer, optional): Number of cores for
                a spawn-based multiprocessing pool. ncores=1 does not use
                multiprocessing. For ncores > 1, user-supplied logl and
                model functions must be pickleable, such as functions
                defined at module scope. Defaults to 1.
            grcheck (bool, optional): Whether to check Gelman-Rubin
                statistics. Defaults to False.
            pt (bool, optional): Whether to use ptemcee; otherwise,
                emcee is used. Defaults to False.
            seed (int or np.integer or None, optional): Independent MCMC seed
                from 0 through 2**32-1. Booleans, floats and arrays are rejected.
                None uses fresh system entropy. Defaults to None.
        """
        _validate_mcmc_run(nwalkersperdim, ntemps, nsteps, nburnin,
                           ntry, ncores)
        self._random = np.random.RandomState(_mcmc_seed(seed))
        nwalkers = nwalkersperdim * self.dim  # must be even and >= 2 * dim
        if ntemps > 1:
            pt = True
        active_bar = None
        try:
            if self.progressbar:
                tqdm = _import_fitting_package("tqdm").tqdm
                active_bar = tqdm(total=int(ntry * nsteps))
                active_bar.set_description('Sampling')
            samples = None
            sampler = None
            for i in range(1, ntry + 1):
                if pos0 is None:
                    pos0 = self._get_pos0(ntemps=ntemps, nwalkers=nwalkers, pt=pt)
                sampler = self._run_sampler(pos0=pos0, pt=pt, ncores=ncores,
                                            ntemps=ntemps, nsteps=nsteps,
                                            nwalkers=nwalkers,
                                            progress=active_bar)
                samples = self._get_samples(sampler=sampler,
                                            nburnin=nburnin, pt=pt)
                i = _check_GR(samples=samples, nwalkers=nwalkers,
                              ndata=self.ndata, dim=self.dim,
                              i=i, ntry=ntry, grcheck=grcheck)
            if savechain is not None:
                np.save(savechain.removesuffix('.npy') + '.npy', samples)
            self.lnp, self.popt = self._get_lnp_popt(sampler=sampler, pt=pt,
                                                     nburnin=nburnin)
            self.plow, self.pmid, self.phigh = self._get_percentiles(samples)
            self.samples = samples
        finally:
            if active_bar is not None:
                active_bar.close()

    def plotcorner(self, labels: list[str] | None = None,
                   cornerrange: list[float | tuple[float, float] | list[float]]
                   | np.ndarray | None = None,
                   savefig: dict | str | None = None,
                   show: bool = False) -> None:
        """Make the corner plot from self.samples, loading corner on demand.

        Args:
            labels (list, optional): Labels for the corner plot.
                Defaults to None.
            cornerrange (list or np.ndarray, optional): Per-parameter ranges.
                Defaults to None.
            savefig (dict or str, optional): Passed to ``close_figure``.
                Existing files may be overwritten, and the figure is
                closed after saving/showing. Defaults to None.
            show (bool, optional): True means doing plt.show(). Defaults
                to False.
        """
        from plotastrodata.other_utils import close_figure

        corner = _import_fitting_package("corner")
        if labels is None:
            labels = [f'Par {i:d}' for i in range(self.dim)]
        if cornerrange is None:
            cornerrange = self.bounds
        fig = corner.corner(np.reshape(self.samples, (-1, self.dim)),
                            truths=None if self.dim == 1 else self.popt,
                            quantiles=[self.percent[0] / 100,
                                       0.5,
                                       self.percent[1] / 100],
                            show_titles=True, labels=labels,
                            range=cornerrange)
        if self.dim == 1:
            # corner's truth overlay indexes a squeezed Axes as a 2D array.
            fig.axes[0].axvline(self.popt[0], color='#4682b4')
        close_figure(fig, savefig, show, tight=False)

    def plotchain(self, labels: list | None = None,
                  ylim: list | np.ndarray | None = None,
                  savefig: dict | str | None = None,
                  show: bool = False) -> None:
        """Plot parameters as a function of steps using self.samples.
        This method plots nine lines: percent[0], 50%, percent[1]
        percentiles (over the steps by 1% binning) of percent[0], 50%,
        percent[1] percentiles (over the walkers).

        Args:
            labels (list, optional): Labels for the chain plot. Defaults
                to None.
            ylim (list or np.ndarray, optional): Y-range for the chain plot.
                Defaults to None.
            savefig (dict or str, optional): Passed to ``close_figure``.
                Existing files may be overwritten, and the figure is
                closed after saving/showing. Defaults to None.
            show (bool, optional): True means doing plt.show(). Defaults
                to False.
        """
        import matplotlib.pyplot as plt

        from plotastrodata.other_utils import close_figure

        if labels is None:
            labels = [f'Par {i:d}' for i in range(self.dim)]
        if ylim is None:
            ylim = self.bounds
        fig = plt.figure(figsize=(4, 2 * self.dim))
        x = np.arange(np.shape(self.samples)[0])
        naverage = max(1, len(x) // 100)
        nend = len(x) - len(x) % 100 if naverage > 1 else len(x)
        x = x[:nend:naverage]
        for i in range(self.dim):
            y = self.samples[:, :, i]  # steps, walkers, dim
            plist = [self.percent[0], 50, self.percent[1]]
            y = [np.percentile(y, p, axis=1) for p in plist]  # percent over the walkers, steps
            y = [[np.percentile(np.reshape(yy[:nend], (naverage, -1)), p, axis=0)
                  for p in plist] for yy in y]  # percent over the walkers, percent over the steps
            ax = fig.add_subplot(self.dim, 1, i + 1)
            for yy, scale, c in zip(y, [1, 2, 1], ['c', 'b', 'c']):
                for yyy, lw in zip(yy, [0.25, 1, 0.25]):
                    ax.plot(x, yyy, '-', color=c, linewidth=lw * scale)
            ax.set_ylim(ylim[i])
            ax.set_ylabel(labels[i])
            if i < self.dim - 1:
                ax.set_xticks([])
            else:
                ax.set_xlabel('Step')
        close_figure(fig, savefig, show)

    def _set_results_posteriorongrid(self) -> None:
        p = self.p
        p1d = self.p1d
        pargrid = self.pargrid
        if np.all(p == 0):
            print('All posterior is below pcut.')
            self.popt = np.full(self.dim, np.nan)
            self.plow = np.full(self.dim, np.nan)
            self.pmid = np.full(self.dim, np.nan)
            self.phigh = np.full(self.dim, np.nan)
        else:
            i_max = np.unravel_index(np.argmax(p), np.shape(p))[::-1]
            self.popt = np.array([p[i] for p, i in zip(pargrid, i_max)])

            def getpercentile(percent: float) -> np.ndarray:
                a = [np.percentile(g, percent, method='inverted_cdf', weights=p)
                     for g, p in zip(pargrid, p1d)]
                return np.array(a)

            self.plow = getpercentile(self.percent[0])
            self.pmid = getpercentile(50)
            self.phigh = getpercentile(self.percent[1])

    def posteriorongrid(self, ngrid: list[int] | int = 100,
                        log: list[bool] | bool = False,
                        pcut: float = 0) -> None:
        """Calculate the posterior on a grid of ngrid x ngrid x ... x
        ngrid. Stored evidence is a Python float unless the computed
        scalar has extended precision.

        Args:
            ngrid (list, optional): Number of grid on each parameter.
                Defaults to 100.
            log (list, optional): Whether to search in the logarithmic
                space. The percentile is counted in the linear space
                regardless of this option. Defaults to False.
            pcut (float, optional): Posterior is reset to be zero if it
                is below this cut off.
        """
        if isinstance(ngrid, int):
            ngrid = [ngrid] * self.dim
        if isinstance(log, bool):
            log = [log] * self.dim
        pargrid = []
        inzip = [self.bounds[:, 0], self.bounds[:, 1], ngrid, log]
        for start, stop, num, uselog in zip(*inzip):
            spacer = np.geomspace if uselog else np.linspace
            pargrid.append(spacer(start, stop, num))
        p = np.exp(self.logl(np.meshgrid(*pargrid[::-1], indexing='ij')[::-1]))
        p[p < pcut] = 0
        dpar = []
        for pg, uselog in zip(pargrid, log):
            if uselog:
                r = np.sqrt(pg[1] / pg[0])
                dpar.append(pg * (r - r**(-1)))
            else:
                dpar.append(pg * 0 + pg[1] - pg[0])
        vol = np.prod(np.meshgrid(*dpar[::-1], indexing='ij')[::-1], axis=0)
        arrdim = np.arange(self.dim)
        arrdim_r = arrdim[::-1]
        # arrdim[::-1] is becuase the 0th parameter is the innermost axis.
        axlist = [tuple(np.delete(arrdim, i)) for i in arrdim_r]
        p1d = [np.sum(p * vol, axis=a) / np.sum(vol, axis=a) for a in axlist]
        evidence = np.sum(p * vol) / np.sum(vol)
        self.p = p
        self.p1d = p1d
        self.pargrid = pargrid
        self.vol = vol
        self.evidence = _normalize_float(evidence)
        self.arrdim = arrdim
        self.arrdim_r = arrdim_r
        self._set_results_posteriorongrid()

    def _i_eq_j(self, fig: _types.Figure, ax: np.ndarray,
                i: int, k: int) -> None:
        import matplotlib.pyplot as plt

        x = self.pargrid
        y = self.p1d
        s0 = self.pmid[i]
        s1 = self.phigh[i] - self.pmid[i]
        s2 = self.pmid[i] - self.plow[i]
        s0 = f'{s0:.2f}'
        s1 = '^{+' + f'{s1:.2f}' + '}'
        s2 = '_{-' + f'{s2:.2f}' + '}'
        s0 = s0 + s1 + s2
        ax[k] = fig.add_subplot(self.dim, self.dim, k + 1)
        ax[k].plot(x[i], y[i], 'k-', drawstyle='steps-mid')
        ax[k].axvline(self.popt[i])
        ax[k].axvline(self.plow[i], linestyle='--', color='k')
        ax[k].axvline(self.pmid[i], linestyle='--', color='k')
        ax[k].axvline(self.phigh[i], linestyle='--', color='k')
        ax[k].set_title(rf'{self.labels[i]}=${s0}$')
        ax[k].set_xlim(self.cornerrange[i])
        ax[k].set_ylim([0, np.max(y[i]) * 1.2])
        ax[k].set_yticks([])
        if i == self.dim - 1:
            plt.setp(ax[k].get_xticklabels(), rotation=45)
            ax[k].set_xlabel(self.labels[i])
        else:
            plt.setp(ax[k].get_xticklabels(), visible=False)

    def _i_neq_j(self, fig: _types.Figure, ax: np.ndarray,
                 i: int, j: int, k: int) -> None:
        import matplotlib.pyplot as plt

        x = self.pargrid
        sharex = ax[self.dim * (i - 1) + j]
        sharey = ax[self.dim * i + (j - 1)] if j > 1 else None
        ax[k] = fig.add_subplot(self.dim, self.dim, k + 1,
                                sharex=sharex, sharey=sharey)
        axis = tuple(np.delete(self.arrdim_r, [i, j]))
        yy = np.sum(self.p * self.vol, axis=axis) \
            / np.sum(self.vol, axis=axis)
        ax[k].pcolormesh(x[j], x[i], yy, cmap=self.cmap)
        ax[k].contour(x[j], x[i], yy, colors='k',
                      levels=self.levels * np.nanmax(yy))
        ax[k].plot(self.popt[j], self.popt[i], 'o')
        ax[k].axvline(self.popt[j])
        ax[k].axhline(self.popt[i])
        ax[k].set_xlim(self.cornerrange[j])
        ax[k].set_ylim(self.cornerrange[i])
        if j == 0:
            ax[k].set_ylabel(self.labels[i])
            plt.setp(ax[k].get_yticklabels(), rotation=45)
        else:
            plt.setp(ax[k].get_yticklabels(), visible=False)
        if i == self.dim - 1:
            ax[k].set_xlabel(self.labels[j])
            plt.setp(ax[k].get_xticklabels(), rotation=45)
        else:
            plt.setp(ax[k].get_xticklabels(), visible=False)

    def plotongrid(self, show: bool = False, savefig: dict | str | None = None,
                   labels: list[str] | None = None,
                   cornerrange: list[tuple[float, float] | list[float]]
                   | np.ndarray | None = None,
                   cmap: str = 'binary',
                   levels: list[float] = [0.011109, 0.135335, 0.606531]
                   ) -> None:
        """Make the corner plot from the posterior calculated on a grid.

        Args:
            show (bool, optional): Whether to show the corner plot.
                Defaults to False.
            savefig (dict or str, optional): Passed to ``close_figure``.
                Existing files may be overwritten, and the figure is
                closed after saving/showing. Defaults to None.
            labels (list, optional): Labels for the corner plot.
                Defaults to None.
            cornerrange (list or np.ndarray, optional): Per-parameter ranges.
                Defaults to None.
            cmap: (str, optional): cmap for
                matplotlib.pyplot.plt.pcolormesh(). Defaults to 'binary'.
            levels: (list, optional): levels for
                matplotlib.pyplot.plt.contour() relative to the peak.
                Defaults to [exp(-0.5*3^2), exp(-0.5*2^2), exp(-0.5*1^2)].
        """
        import matplotlib.pyplot as plt

        from plotastrodata.other_utils import close_figure

        if labels is None:
            labels = [f'Par {i:d}' for i in self.arrdim]
        if cornerrange is None:
            cornerrange = self.bounds
        self.labels = labels
        self.cornerrange = cornerrange
        self.cmap = cmap
        self.levels = np.array(levels)
        fig = plt.figure(figsize=(2 * self.dim * 1.2, 2 * self.dim * 1.2))
        fig.subplots_adjust(hspace=0.05, wspace=0.05, top=0.87, right=0.87)
        ax = np.empty(self.dim * self.dim, dtype='object')
        for i in self.arrdim:
            for j in self.arrdim:
                if i < j:
                    continue
                k = self.dim * i + j
                if i == j:
                    self._i_eq_j(fig, ax, i, k)
                else:
                    self._i_neq_j(fig, ax, i, j, k)
        del self.labels
        del self.cornerrange
        del self.cmap
        del self.levels
        close_figure(fig, savefig, show, tight=False)

    def getDNSevidence(self, **kwargs: Any) -> dict[str, FloatScalar]:
        """Calculate the Bayesian evidence for a model using dynamic
        nested sampling through dynesty. Evidence and error are Python
        floats unless extended-precision scalar results must be preserved.
        """
        DNS = _import_fitting_package("dynesty").DynamicNestedSampler

        def prior_transform(u: np.ndarray) -> np.ndarray:
            b0 = self.bounds[:, 0]
            b1 = self.bounds[:, 1]
            return b0 + (b1 - b0) * u

        dsampler = DNS(loglikelihood=self.logl,
                       prior_transform=prior_transform,
                       ndim=self.dim, **kwargs)
        dsampler.run_nested(print_progress=False)
        results = dsampler.results
        evidence = np.exp(results.logz[-1])
        error = evidence * results.logzerr[-1]
        self.evidence = _normalize_float(evidence)
        return {'evidence': self.evidence, 'error': _normalize_float(error)}


@dataclass(frozen=True, eq=False)
class MCMCTask:
    """Describe one independent MCMC fit for :class:`MCMCBatch`.

    The data/model arguments have the same meanings as in EmceeCorner.
    ``fit_options`` overrides common options supplied to ``batch.fit``.
    Set the task's ``seed`` explicitly to replay it independently of batch
    position; otherwise the batch derives one before scheduling.

    Containers and arrays are not recursively converted or frozen. Do not
    mutate them while a batch is running. Callbacks must be thread-safe for
    the thread backend and pickleable for the process backend.
    """

    bounds: np.ndarray | list[list[float]]
    logl: Callable | None = None
    model: Callable | None = None
    xdata: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...] | None = None
    ydata: np.ndarray | None = None
    sigma: FloatInput | np.ndarray = 1
    percent: RealSequence = (16, 84)
    seed: IntegerScalar | None = None
    fit_options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class MCMCResult:
    """Ordered batch result with the effective, replayable Python integer seed.

    bounds, popt, plow, pmid and phigh are NumPy arrays from the fit, with
    unchanged computed dtypes, including any extended precision. samples and
    lnp are compact post-burn-in arrays at the sampled (cold) temperature,
    without backing storage for discarded steps or other temperatures, unless
    ``keep_samples=False``, when both are None. Frozen fields do not make the
    contained arrays read-only.
    """

    bounds: np.ndarray
    popt: np.ndarray
    plow: np.ndarray
    pmid: np.ndarray
    phigh: np.ndarray
    seed: int
    samples: np.ndarray | None
    lnp: np.ndarray | None


def _run_mcmc_task(init: dict[str, Any], options: dict[str, Any],
                   keep_samples: bool) -> MCMCResult:
    """Execute in a thread or spawned worker; never create a nested pool."""
    fitter = EmceeCorner(**init, progressbar=False)
    fitter.fit(**options)
    return MCMCResult(
        bounds=fitter.bounds,
        # popt can be a view into the entire chain: detach even for summaries.
        popt=fitter.popt.copy(), plow=fitter.plow, pmid=fitter.pmid,
        phigh=fitter.phigh, seed=options['seed'],
        # Sampler views retain burn-in and, for ptemcee, all temperatures.
        # Detach at the batch boundary without changing standalone fit storage.
        samples=fitter.samples.copy() if keep_samples else None,
        lnp=fitter.lnp.copy() if keep_samples else None)


class MCMCBatch:
    """Run independent MCMC tasks through a reusable executor.

    Use as a context manager, or call close() explicitly. The executor starts
    lazily on the first nonempty batch and is reused across fit() calls.
    Results are in input order. Separate tasks own separate fitter instances;
    every task must use ncores=1 and has per-fit progress disabled.

    Args:
        backend (str): 'process' (default, spawn), 'thread', or 'serial'.
            Threads also work on ordinary Python, but Python-heavy callbacks
            benefit primarily when the actual GIL is disabled. This option
            neither changes nor forces the interpreter's GIL setting.
        max_workers (int or np.integer or None): Positive worker limit.
            None chooses up to four available CPUs. Ignored by serial execution.
        keep_samples (bool): Keep compact post-burn-in chains and log
            probabilities at the cold temperature.
            False transfers only bounds, parameters, percentiles and seed.

    Use only one fit/close operation at a time per batch instance. With threads,
    callbacks must be thread-safe and inputs must not be modified during a fit.
    Keep plotting in the calling/main thread. Process callbacks must be defined
    in importable modules; guard script entry points for spawn.
    """

    def __init__(self, backend: Literal['process', 'thread', 'serial'] = 'process',
                 max_workers: IntegerScalar | None = None, *,
                 keep_samples: bool = True) -> None:
        import os
        from threading import Lock

        if backend not in ('process', 'thread', 'serial'):
            raise ValueError("backend must be 'process', 'thread', or 'serial'.")
        if max_workers is None:
            available = getattr(os, 'process_cpu_count', os.cpu_count)()
            max_workers = min(4, available or 1)
        _require_integer(max_workers, 'max_workers')
        if not isinstance(keep_samples, bool):
            raise TypeError('keep_samples must be a Python bool.')
        self._backend = backend
        self._max_workers = int(max_workers)
        self._keep_samples = keep_samples
        self._executor: Any = None
        self._closed = False
        self._lock = Lock()

    @property
    def backend(self) -> str:
        """Selected execution backend."""
        return self._backend

    @property
    def max_workers(self) -> int:
        """Configured parallel worker limit as a Python integer."""
        return self._max_workers

    @property
    def keep_samples(self) -> bool:
        """Whether results include chains and log probabilities."""
        return self._keep_samples

    @property
    def closed(self) -> bool:
        """Whether close() has completed; a Python boolean."""
        return self._closed

    def __enter__(self) -> MCMCBatch:
        if self._closed:
            raise RuntimeError('MCMCBatch is closed.')
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc: BaseException | None, traceback: TracebackType | None
                 ) -> None:
        self.close()

    def close(self) -> None:
        """Wait for worker shutdown; repeated calls are harmless.

        A simultaneous fit/close operation on this instance raises RuntimeError.
        Closed instances cannot run another batch.
        """
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('MCMCBatch is already running an operation.')
        try:
            if self._closed:
                return
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None
            self._closed = True
        finally:
            self._lock.release()

    def _get_executor(self) -> Any:
        if self._executor is None:
            if self._backend == 'process':
                from concurrent.futures import ProcessPoolExecutor
                from multiprocessing import get_context

                self._executor = ProcessPoolExecutor(
                    max_workers=self._max_workers,
                    mp_context=get_context('spawn'))
            else:
                from concurrent.futures import ThreadPoolExecutor

                self._executor = ThreadPoolExecutor(max_workers=self._max_workers)
        return self._executor

    def fit(self, tasks: Iterable[MCMCTask], *,
            seed: IntegerScalar | None = None, **fit_options: Any
            ) -> list[MCMCResult]:
        """Fit tasks in input order, reusing this instance's executor.

        Common options are forwarded to EmceeCorner.fit and overridden by
        task.fit_options. ncores must be 1. Task seeds belong in task.seed,
        not task.fit_options. A batch seed derives seeds by input position;
        explicit task seeds override them. Repeating a seed and inputs is
        independent of scheduling. None uses fresh entropy. Effective seeds
        in results are Python integers and can replay individual fits.

        Empty batches return [] without starting workers. In process mode,
        pickleability is checked before dispatch. Callback/fit exceptions are
        re-raised with a zero-based task-index note; queued jobs are cancelled
        and running jobs finish before the exception is returned. Ordinary
        task failures do not close the executor. A crashed worker can break
        it, requiring a new MCMCBatch. No partial result list is returned.

        savechain is supported with distinct normalized paths within a batch.
        Files already written are not rolled back if another task fails.
        Arrays, including zero-dimensional or extended-precision inputs, are
        passed through without generic scalar/dtype conversion. Sampler result
        arrays retain their computed dtypes.
        """
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('MCMCBatch is already running an operation.')
        try:
            if self._closed:
                raise RuntimeError('MCMCBatch is closed.')
            return self._fit(tasks, seed, fit_options)
        finally:
            self._lock.release()

    def _fit(self, tasks: Iterable[MCMCTask], seed: IntegerScalar | None,
             common: dict[str, Any]) -> list[MCMCResult]:
        from inspect import signature
        from pathlib import Path

        fit_signature = signature(EmceeCorner.fit)
        fit_signature.bind(None, **common)
        root_seed = _mcmc_seed(seed)
        jobs = list(tasks)
        children = np.random.SeedSequence(root_seed).spawn(len(jobs))
        payloads = []
        saved_paths = set()
        for index, (task, child) in enumerate(zip(jobs, children)):
            try:
                if not isinstance(task, MCMCTask):
                    raise TypeError('Every task must be an MCMCTask.')
                if 'seed' in task.fit_options:
                    raise ValueError('Use MCMCTask.seed instead of fit_options["seed"].')
                task_seed = _mcmc_seed(task.seed)
                effective_seed = (int(child.generate_state(1)[0])
                                  if task_seed is None else task_seed)
                bound = fit_signature.bind(None, **{**common,
                                                    **task.fit_options,
                                                    'seed': effective_seed})
                bound.apply_defaults()
                options = dict(bound.arguments)
                del options['self']
                _validate_mcmc_run(*(options[name] for name in
                                     ('nwalkersperdim', 'ntemps', 'nsteps',
                                      'nburnin', 'ntry', 'ncores')))
                if options['ncores'] != 1:
                    raise ValueError('Batch tasks require ncores=1; use max_workers for parallelism.')
                # Normalize only our public seed metadata, not user containers.
                options['seed'] = effective_seed
                filename = options['savechain']
                if filename is not None:
                    if not isinstance(filename, str):
                        raise TypeError('savechain must be a string or None.')
                    path = Path(filename.removesuffix('.npy') + '.npy').resolve()
                    if path in saved_paths:
                        raise ValueError('Batch savechain paths must be distinct.')
                    saved_paths.add(path)
                    # Reused process workers may have an older working directory.
                    options['savechain'] = str(path)
                init = {name: getattr(task, name) for name in
                        ('bounds', 'logl', 'model', 'xdata', 'ydata', 'sigma', 'percent')}
                payload = (init, options, self._keep_samples)
                if self._backend == 'process':
                    import pickle

                    try:
                        pickle.dumps(payload)
                    except (pickle.PicklingError, AttributeError, TypeError) as exc:
                        raise TypeError('Process batch tasks must be pickleable;'
                                        ' define callbacks in importable modules.') from exc
                payloads.append(payload)
            except Exception as exc:
                exc.add_note(f'MCMCBatch task index {index} (zero-based).')
                raise
        if self._backend == 'serial':
            results = []
            for index, payload in enumerate(payloads):
                try:
                    results.append(_run_mcmc_task(*payload))
                except Exception as exc:
                    exc.add_note(f'MCMCBatch task index {index} (zero-based).')
                    raise
            return results
        if not payloads:
            return []
        from concurrent.futures import as_completed

        executor = self._get_executor()
        futures = {}
        try:
            for index, payload in enumerate(payloads):
                futures[executor.submit(_run_mcmc_task, *payload)] = index
            completed = {}
            for future in as_completed(futures):
                index = futures[future]
                try:
                    completed[index] = future.result()
                except Exception as exc:
                    exc.add_note(f'MCMCBatch task index {index} (zero-based).')
                    raise
            return [completed[index] for index in range(len(payloads))]
        except BaseException:
            for future in futures:
                future.cancel()
            # Drain active work without re-raising completed task exceptions.
            for future in futures:
                if not future.done():
                    try:
                        future.result()
                    except BaseException:
                        pass
            raise


def _gaussian_shape(value: RealSequence, name: str) -> np.ndarray:
    """Validate a single FWHM/angle triple without narrowing precision."""
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise TypeError(f'{name} must be a list, tuple, or array of three reals.')
    if np.shape(value) != (3,):
        raise ValueError(f'{name} must have shape (3,).')
    if any(isinstance(v, (bool, np.bool_))
           or not isinstance(v, (int, float, np.integer, np.floating))
           for v in value):
        raise TypeError(f'{name} entries must be real scalars,'
                        ' excluding booleans.')
    shape = np.asarray(value, dtype=np.result_type(*value, np.float64))
    if not np.all(np.isfinite(shape)) or np.any(shape[:2] < 0):
        raise ValueError(f'{name} requires finite values'
                         ' and nonnegative widths.')
    return shape


def _combine_gaussians(first: RealSequence, second: RealSequence,
                       subtract: bool
                       ) -> GaussianShape:
    """Combine squared FWHM matrices through their trace and anisotropy."""
    g1 = _gaussian_shape(first, 'observed' if subtract else 'gaussian1')
    g2 = _gaussian_shape(second, 'kernel' if subtract else 'gaussian2')
    dtype = np.result_type(g1.dtype, g2.dtype)
    g1, g2 = g1.astype(dtype), g2.astype(dtype)
    scale = max(*g1[:2], *g2[:2])
    if scale == 0:
        zero = _normalize_float(dtype.type(0), force_float=True)
        return zero, zero, zero
    # Scaling before squaring avoids overflow for large finite widths.
    a, b = (g1[:2] / scale)**2
    c, d = (g2[:2] / scale)**2
    t, p = np.deg2rad(2 * (np.array([g1[2], g2[2]]) % 180))
    sign = -1 if subtract else 1
    trace = a + b + sign * (c + d)
    real = (a - b) * np.cos(t) + sign * (c - d) * np.cos(p)
    imag = (a - b) * np.sin(t) + sign * (c - d) * np.sin(p)
    anisotropy = np.hypot(real, imag)
    eigenvalues = np.array([(trace + anisotropy) / 2,
                            (trace - anisotropy) / 2])
    tolerance = 32 * np.finfo(dtype).eps * (a + b + c + d)
    if np.any(eigenvalues < -tolerance):
        raise ValueError('The kernel cannot be deconvolved'
                         ' from the observed Gaussian.')
    widths = np.sqrt(np.maximum(eigenvalues, 0)) * scale
    angle = (dtype.type(0) if anisotropy <= tolerance else
             (np.rad2deg(np.arctan2(imag, real)) / 2 + 90) % 180 - 90)
    if not np.all(np.isfinite(widths)):
        raise ValueError('The resulting Gaussian widths'
                         ' exceed the numeric range.')
    values = (*widths, angle)
    return tuple(_normalize_float(v, force_float=True) for v in values)


def gaussian_convolve(gaussian1: RealSequence, gaussian2: RealSequence
                      ) -> GaussianShape:
    """Return the shape of the convolution of two centered Gaussians.

    Args:
        gaussian1: (major FWHM, minor FWHM, PA in degrees), as a list,
            tuple, or one-dimensional array. Widths must be finite and
            nonnegative; zero widths represent limiting Gaussian shapes.
            Reversed major/minor widths are accepted: PA always describes
            the first width. Boolean and non-real entries are rejected.
        gaussian2: Another shape in the same length units and coordinate
            frame. PA is measured from +y toward +x. Inputs already in a
            swapped frame require no additional angle transformation;
            display flips have no effect.

    Returns:
        GaussianShape: (major FWHM, minor FWHM, PA), with major >= minor and
        PA in [-90, 90). Circular results use PA=0, including shapes whose
        anisotropy is within numerical tolerance. Scalars are Python floats,
        except that extended-precision NumPy floating scalars are preserved.
        Input arrays are never modified. Only shape is calculated, not
        amplitude, flux, or centroid.

    Raises:
        TypeError: Inputs or their entries have unsupported types.
        ValueError: Shapes, values, or the resulting numeric range are invalid.
    """
    return _combine_gaussians(gaussian1, gaussian2, subtract=False)


def gaussian_deconvolve(observed: RealSequence, kernel: RealSequence
                        ) -> GaussianShape:
    """Return the Gaussian shape that convolved with kernel gives observed.

    Args:
        observed: Observed (major FWHM, minor FWHM, PA in degrees).
        kernel: Gaussian shape to remove, in the same units and frame.
            Both inputs follow gaussian_convolve's validation and angle
            conventions, including support for reversed widths and zeros.

    Returns:
        GaussianShape: Intrinsic (major FWHM, minor FWHM, PA), ordered and normalized
        as in gaussian_convolve. Ordinary scalars are Python floats;
        extended-precision NumPy floating scalars are preserved. Zero widths
        are allowed. Circular and all-zero results use PA=0. Small negative
        squared widths within 32 machine epsilons of the summed input
        squared-width scale are clipped to zero. Inputs are never modified.

    Raises:
        TypeError: Inputs or entries have unsupported types.
        ValueError: Inputs are invalid, or covariance subtraction has a
            negative eigenvalue beyond rounding tolerance, so no Gaussian
            solution exists. This is analytic shape deconvolution, not image
            deconvolution or a statistical upper limit for unresolved sources.
    """
    return _combine_gaussians(observed, kernel, subtract=True)


def gaussian1d(x: np.ndarray | FloatInput,
               amplitude: float, xo: float, fwhm: float,
               ) -> FloatScalar | np.ndarray:
    """One dimensional Gaussian function.

    Args:
        x (float or np.floating or np.ndarray): Variable of the Gaussian
            function.
        amplitude (float): Peak value.
        xo (float): Offset in the x direction.
        fwhm (float): Full width at half maximum.

    Returns:
        float or np.longdouble or np.ndarray: Gaussian values with the
        shape of x. Ordinary scalars are Python floats; extended-precision
        scalars retain their types. Array coordinates, including zero-dimensional
        arrays, produce arrays with the computed dtype.
    """
    g = amplitude * np.exp2(-4 * (((x - xo) / fwhm)**2))
    array_output = isinstance(x, np.ndarray)
    return _normalize_float(g, force_float=True, array_output=array_output)


def gaussian2d(xy: np.ndarray | list[float | np.ndarray]
               | tuple[float | np.ndarray, float | np.ndarray],
               amplitude: float, xo: float, yo: float,
               fwhm_major: float, fwhm_minor: float, pa: float
               ) -> FloatScalar | np.ndarray:
    """Two dimensional Gaussian function.

    Args:
        xy (np.ndarray or list or tuple): A pair of (x, y).
        amplitude (float): Peak value.
        xo (float): Offset in the x direction.
        yo (float): Offset in the y direction.
        fwhm_major (float): Full width at half maximum in the major axis
            (but can be shorter than the minor axis).
        fwhm_minor (float): Full width at half maximum in the minor axis
            (but can be longer then the major axis).
        pa (float): Position angle of the major axis from the +y axis to
            the +x axis in the unit of degree.

    Returns:
        float or np.longdouble or np.ndarray: Gaussian values with the
        shape of each coordinate.
        Ordinary scalars are Python floats; extended-precision scalars
        and arrays retain their types.
    """
    x, y = xy
    array_output = isinstance(x, np.ndarray) or isinstance(y, np.ndarray)
    s, t = dot2d(Mrot(-pa), [y - yo, x - xo])
    g = amplitude * np.exp2(-4 * ((s / fwhm_major)**2 + (t / fwhm_minor)**2))
    return _normalize_float(g, force_float=True, array_output=array_output)


def gaussfit1d(xdata: np.ndarray, ydata: np.ndarray,
               sigma: FloatInput | np.ndarray | None = None,
               show: bool = False, progressbar: bool = False,
               **kwargs: Any) -> dict:
    """Gaussian fitting to a pair of 1D arrays.

    NaN and infinite values in xdata or ydata are rejected. Both arrays
    must contain at least two values and have nonzero ranges. Two fitting
    passes are always performed: broad initial bounds, then bounds refined
    around the first result. Noise is estimated only when sigma is None.
    A ``seed`` in kwargs is forwarded to fit for each sampling pass;
    NumPy's global random seed does not control these fits.

    Args:
        xdata (np.ndarray): ydata is compared with Gauss(xdata).
        ydata (np.ndarray): ydata is compared with Gauss(xdata).
        sigma (FloatInput | np.ndarray | None): Noise level of ydata.
            Defaults to None: print a notice and estimate sigma from the
            residuals of an initial fit.
        show (bool, optional): True means to show the best-fit
            parameters and uncertainties. Defaults to False.
        progressbar (bool): Display the MCMC progress bar. Defaults to False.

    Returns:
        dict: popt and perr are arrays. Scalar sigma, including a supplied
        integer, is a Python float, except that extended precision is preserved.
        Array-valued sigma retains its dtype.
    """
    if not np.all(np.isfinite(xdata)) or not np.all(np.isfinite(ydata)):
        raise ValueError('gaussfit1d requires finite samples; crop or remove'
                         ' NaN and infinite values before fitting.')
    if np.size(xdata) < 2 or np.size(ydata) < 2:
        raise ValueError('gaussfit1d requires at least two samples.')
    if np.min(ydata) == np.max(ydata):
        raise ValueError('gaussfit1d requires at least two samples'
                         ' with different values.')
    if np.min(xdata) == np.max(xdata):
        raise ValueError('gaussfit1d requires at least'
                         ' two different coordinates.')
    if sigma is None:
        print('gaussfit1d: sigma is None;'
              ' estimating noise from an initial fit.')
    xmin, xmax = np.min(xdata), np.max(xdata)
    ymin, ymax = np.min(ydata), np.max(ydata)
    xw = xmax - xmin
    yw = ymax - ymin
    dx = np.abs(xdata[1] - xdata[0])
    bounds = [[ymin - yw * 10, ymax + yw * 10], [xmin, xmax], [dx, xw]]
    sigtmp = (max(np.abs(ymin), np.abs(ymax)) * 0.01
              if sigma is None else sigma)
    for i in range(2):
        fitter = EmceeCorner(bounds=bounds, model=gaussian1d,
                             sigma=sigtmp, xdata=xdata, ydata=ydata,
                             progressbar=progressbar)
        fitter.fit(**kwargs)
        a, center, width = fitter.popt
        bounds = [sorted([a / 2, a * 2]),
                  [center - width, center + width],
                  [width / 2, width * 2]]
        if i == 0 and sigma is None:
            sigtmp = np.std(ydata - gaussian1d(xdata, *fitter.popt))
    popt = fitter.popt
    plow = fitter.plow
    phigh = fitter.phigh
    perr = (phigh - plow) / 2
    if show:
        print('Gauss (peak, center, FWHM):', popt)
        print('Gauss uncertainties:', perr)
        if sigma is None:
            print('Estimated sigma: ', sigtmp)
    return {'popt': popt, 'perr': perr,
            'sigma': _normalize_float(sigtmp, force_float=True)}


def gaussfit2d(xdata: np.ndarray, ydata: np.ndarray, zdata: np.ndarray,
               sigma: FloatInput | np.ndarray | None = None,
               show: bool = False, progressbar: bool = False,
               **kwargs: Any) -> dict:
    """Fit a two-dimensional Gaussian to zdata on the xdata/ydata grid.

    Nonfinite image pixels are rejected. At least two pixels with
    different values are required. A ``seed`` in kwargs is forwarded to fit
    for each sampling pass; NumPy's global seed does not control these fits.

    Args:
        xdata (np.ndarray): zdata is compared with Gauss(xdata, ydata).
        ydata (np.ndarray): zdata is compared with Gauss(xdata, ydata).
        zdata (np.ndarray): zdata is compared with Gauss(xdata, ydata).
        sigma (FloatInput | np.ndarray | None): Noise level of zdata.
            Defaults to None: print a notice and estimate sigma from the
            residuals of an initial fit.
        show (bool, optional): True means to show the best-fit
            parameters and uncertainties. Defaults to False.
        progressbar (bool): Display the MCMC progress bar. Defaults to False.

    Returns:
        dict: popt and perr are arrays. Scalar sigma, including a supplied
        integer, is a Python float, except that extended precision is preserved.
        Array-valued sigma retains its dtype.
    """
    if sigma is None:
        print('gaussfit2d: sigma is None;'
              ' estimating noise from an initial fit.')
    xmin, xmax = np.min(xdata), np.max(xdata)
    ymin, ymax = np.min(ydata), np.max(ydata)
    if not np.all(np.isfinite(zdata)):
        raise ValueError('gaussfit2d requires finite pixels; crop or remove'
                         ' NaN and infinite values before fitting.')
    if np.size(zdata) < 2 or np.min(zdata) == np.max(zdata):
        raise ValueError('gaussfit2d requires at least two pixels'
                         ' with different values.')
    zmin, zmax = np.min(zdata), np.max(zdata)
    xw = xmax - xmin
    yw = ymax - ymin
    zw = zmax - zmin
    dx = min(np.abs(xdata[1] - xdata[0]), np.abs(ydata[1] - ydata[0]))
    xw = max(xw, yw)
    xy = np.meshgrid(xdata, ydata)
    sigtmp = (max(np.abs(zmin), np.abs(zmax)) * 0.01
              if sigma is None else sigma)

    def model(xy: np.ndarray | list[np.ndarray] | tuple[np.ndarray, ...],
              a: float, cx: float, cy: float,
              wmaj: float, wmin: float, pa: float
              ) -> np.ndarray | FloatScalar:
        if wmaj < wmin:
            return np.inf
        else:
            return gaussian2d(xy, a, cx, cy, wmaj, wmin, pa)

    bounds = [[zmin - zw * 10, zmax + zw * 10],
              [xmin, xmax], [ymin, ymax],
              [dx, xw], [dx, xw], [-90, 90]]
    for i in range(2):
        fitter = EmceeCorner(bounds=bounds, model=model,
                             sigma=sigtmp, xdata=xy, ydata=zdata,
                             progressbar=progressbar)
        fitter.fit(**kwargs)
        a, cx, cy, wmaj, wmin, pa = fitter.popt
        wmax = max(wmaj, wmin)
        bounds = [sorted([a / 2, a * 2]),
                  [cx - wmax, cx + wmax], [cy - wmax, cy + wmax],
                  [wmaj / 2, wmaj * 2], [wmin / 2, wmin * 2],
                  [pa - 45, pa + 45]]
        if i == 0 and sigma is None:
            sigtmp = np.std(zdata - gaussian2d(xy, *fitter.popt))
    popt = fitter.popt
    popt[-1] = (popt[-1] + 90) % 180 - 90
    perr = (fitter.phigh - fitter.plow) / 2
    if show:
        print('Gauss (peak, center, FWHM):', popt)
        print('Gauss uncertainties:', perr)
        if sigma is None:
            print('Estimated sigma: ', sigtmp)
    return {'popt': popt, 'perr': perr,
            'sigma': _normalize_float(sigtmp, force_float=True)}
