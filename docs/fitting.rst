Independent MCMC fits
=====================

``EmceeCorner`` keeps parameter bounds, progress settings and MCMC random state
independent between instances. You can fit separate instances concurrently on
the supported Python versions when your likelihood/model callbacks are thread-safe.
Do not call methods concurrently on the same instance, mutate shared callback
data during sampling, or plot from worker threads.

Reproducible sampling
---------------------

Supply a seed to ``fit`` for reproducible initial walker positions and sampler
proposals, with either ``emcee`` or parallel-tempered ``ptemcee``::

    fitter.fit(nwalkersperdim=4, nsteps=1000, nburnin=250, seed=42)

Each call starts its own random stream. Repeating a fit with the same seed and
inputs reproduces its chain within the same sampler/software environment,
regardless of other fits. Different seeds select different streams. With
``seed=None`` (the default), fresh system entropy is used. Seeds accept Python
and NumPy integer scalars from 0 through ``2**32 - 1``; booleans, floats and arrays
are rejected.

``np.random.seed`` no longer controls MCMC fits, and fitting does not advance
NumPy's global random stream. Use ``fit(seed=...)`` instead. The convenience
functions ``gaussfit1d`` and ``gaussfit2d`` also accept ``seed`` through their
forwarded fit options; it controls each of their two sampling passes.

``samples`` and ``lnp`` contain post-burn-in values at the cold temperature.
The percentile summaries use those samples. ``popt`` is the point with the
highest cold-chain log probability across all steps, including burn-in.

Independent streams do not make user callbacks deterministic: callbacks that
use shared randomness or mutable state must manage that state themselves.
The seed controls MCMC sampling, not ``getDNSevidence``; pass dynesty's own
random-state option through that method when needed.

Concurrent instances
---------------------

For example, these two fits use different bounds and seeds::

    from concurrent.futures import ThreadPoolExecutor
    from functools import partial

    import numpy as np
    from plotastrodata.fitting_utils import EmceeCorner

    def log_likelihood(parameters, center):
        return -0.5 * np.sum((parameters - center)**2)

    def fit_one(center, seed):
        fitter = EmceeCorner(
            bounds=[[center - 4, center + 4], [-4, 4]],
            logl=partial(log_likelihood, center=np.array([center, 0.])))
        fitter.fit(nwalkersperdim=4, nsteps=1000, nburnin=250,
                   ncores=1, seed=seed)
        return fitter

    if __name__ == '__main__':
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(fit_one, -5., 42),
                    pool.submit(fit_one, 5., 43)]
            fitters = [job.result() for job in jobs]

Threaded speed depends on the callback, numerical libraries and interpreter.
Free-threaded Python can help Python-heavy callbacks when all used dependencies
support it; correctness of independent instances does not guarantee a speedup.

Likelihood worker processes and progress
-----------------------------------------

``fit(ncores=...)`` still controls the process pool for likelihood evaluations
within a single fit. Pools now use ``spawn`` on every platform, so worker startup
may cost more than a fork-based pool. For ``ncores > 1``, define likelihood/model
functions at module scope in an importable Python file and guard the entry point
with ``if __name__ == '__main__':``. Closures and lambdas are rejected with a
pickleability error for both samplers. Bound priors carry the relevant instance's
bounds to workers; they do not depend on process-global configuration.

When fitting multiple instances concurrently, ``ncores=1`` avoids creating a
separate process pool for every fit. Each progress bar belongs to its fit and
counts sampling iterations (``ntry * nsteps``), rather than likelihood calls.
Updates and cleanup happen in the fit's calling thread, including when likelihood
work runs in processes. Progress is enabled with ``EmceeCorner(progressbar=True)``.

Standalone priors
------------------

``fitter.logp(parameters)`` evaluates the uniform prior using that fitter's
bounds. Standalone calls must now supply them explicitly::

    import numpy as np
    from plotastrodata.fitting_utils import logp

    value = logp(np.array([0., 0.]), bounds=[[-1., 1.], [-2., 2.]])

The result is a Python ``float``: ``0.0`` strictly inside all bounds and
negative infinity otherwise, including exactly on a boundary. There is no
implicit "last constructed fitter" prior. Constructor bounds and percentile
lists are copied so later changes to the supplied containers do not affect
another fitter.
