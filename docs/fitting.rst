Independent MCMC fits
=====================

``EmceeCorner`` keeps parameter bounds, progress settings and MCMC random state
independent between instances. You can fit separate instances concurrently on
Python 3.12 and newer when your likelihood/model callbacks are thread-safe.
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

Independent streams do not make user callbacks deterministic: callbacks that
use shared randomness or mutable state must manage that state themselves.
The seed controls MCMC sampling, not ``getDNSevidence``; pass dynesty's own
random-state option through that method when needed.

Reusable batch fitting
-----------------------

``MCMCBatch`` schedules complete, independent fits and reuses its executor across
calls. Each ``MCMCTask`` contains the bounds and likelihood/model inputs accepted
by ``EmceeCorner``. Results are ``MCMCResult`` objects in the original task order.

A complete process-based example, to run from an importable Python script::

    from functools import partial
    import numpy as np
    from plotastrodata.fitting_utils import MCMCBatch, MCMCTask

    def log_likelihood(parameters, center):
        return -0.5 * np.sum((parameters - center)**2)

    if __name__ == '__main__':
        tasks = [
            MCMCTask([[-9., -1.], [-4., 4.]],
                     logl=partial(log_likelihood, center=np.array([-5., 0.]))),
            MCMCTask([[1., 9.], [-4., 4.]],
                     logl=partial(log_likelihood, center=np.array([5., 0.]))),
        ]
        options = dict(nwalkersperdim=4, nsteps=1000, nburnin=250)
        with MCMCBatch('process', max_workers=4, keep_samples=False) as batch:
            first = batch.fit(tasks, seed=42, **options)
            second = batch.fit(tasks, seed=43, **options)  # reuses workers
        for result in first:
            print(result.popt, result.plow, result.phigh, result.seed)

The default backend is ``'process'`` and uses spawn. ``max_workers`` accepts
positive Python/NumPy integers; booleans, floats and arrays are rejected. If
omitted, it selects up to four available CPUs. The other backends are ``'thread'``
and ``'serial'``. Serial execution creates no executor and ignores the worker
limit. An empty task iterable returns an empty list without starting workers.

For free-threaded Python, select threads explicitly::

    with MCMCBatch('thread', max_workers=4) as batch:
        results = batch.fit(tasks, seed=42, **options)

Threads also work on ordinary Python, including 3.12, but can be slower for
Python-heavy MCMC. The backend does not force or change the GIL setting.
Check the actual GIL state after importing relevant model dependencies when
assessing free-threaded performance. Callbacks must be thread-safe, input arrays
must not be modified while work is running, and plotting belongs in the main
thread. Prefer reusable processes for portable sustained throughput and consider
free-threaded threads for startup-sensitive or memory-constrained workloads.
Serial execution is useful for small jobs that cannot amortize startup.

Every batch task uses ``ncores=1`` and disables the per-fit progress bar.
Specifying ``ncores>1`` raises ``ValueError``; ``max_workers`` controls batch
parallelism. Existing standalone ``EmceeCorner.fit(ncores=...)`` behavior is
unchanged. Process jobs require pickleable callbacks and inputs; serial/thread
jobs may use closures. Process pickleability is checked before dispatch.

Task options and seeds
~~~~~~~~~~~~~~~~~~~~~~~

Common ``batch.fit`` keyword options go to ``EmceeCorner.fit``. A task can
override them using ``fit_options``, including selecting parallel tempering::

    task = MCMCTask(bounds=[[-4., 4.], [-4., 4.]], logl=my_log_likelihood,
                    seed=123, fit_options={'ntemps': 3, 'nsteps': 2000})

Use ``task.seed`` rather than putting ``seed`` in ``task.fit_options``.
``batch.fit(seed=...)`` derives task seeds by input position before scheduling;
an explicit task seed overrides its derived seed. Results contain the effective
seed as a Python integer. Repeating a batch seed and ordered input reproduces
the fits within the same software environment, independently of worker order.
Without a batch seed, fresh entropy is used. Batch seeds follow the same
integer rules and 32-bit range as individual fit seeds.

Each batch call starts seed derivation from its own input position zero. Use
explicit task seeds to preserve a fit's stream when reordering or splitting
batches. To replay a result with ``EmceeCorner``, use its original inputs/options
and call ``fit(seed=result.seed)``. NumPy's global random state is not used for
batch seed derivation. Randomness inside user callbacks remains their responsibility.

Results, files and lifetime
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each result provides ``bounds``, ``popt``, ``plow``, ``pmid``, ``phigh``,
``seed``, ``samples`` and ``lnp``. Arrays keep their computed dtypes, including
any extended precision. Generic task inputs are not recursively normalized;
array dtypes and zero-dimensional arrays are preserved. The underlying fitter
still determines which input shapes are valid and any numerical promotion.

``keep_samples=True`` is the default and returns the complete post-burn-in
chain and log probabilities at the cold temperature. These arrays have compact
storage and do not retain discarded burn-in or other temperatures.
``keep_samples=False`` sets both to ``None``,
reducing process transfers and allowing chain storage to be released after
summarizing the fit. Bounds/parameters/percentiles and the effective seed are
always returned. Task/result fields are frozen, but their arrays and dictionaries
are not recursively frozen. Do not mutate shared inputs during a batch.

``savechain`` may be set in task options with a distinct filename per task.
Normalized output paths must differ within one batch. Paths are resolved in
the caller before dispatch, so reused workers write to the intended location
if the caller changes directories between batches. As with standalone fits,
existing chain files are overwritten. Files already written are not rolled back
if another task fails.

Use the batch object as a context manager or call ``close()`` explicitly.
Workers start lazily and remain alive until close; closing twice is harmless.
Closed objects cannot be reused. Simultaneous ``fit``/``close`` operations on
one batch object raise ``RuntimeError``; separate instances can operate independently.

Callback/fit exceptions propagate with a note containing the zero-based task
index. Queued jobs are cancelled and running jobs finish before the exception
returns. No partial result list is returned. The pool remains usable after an
ordinary task exception. A worker-process crash can break the executor and
requires a new batch instance. Run counts, option names, duplicate output paths
and process pickleability are checked before dispatch; model/constructor errors
can still occur while other tasks are running.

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

    from plotastrodata.fitting_utils import logp

    value = logp(np.array([0., 0.]), bounds=[[-1., 1.], [-2., 2.]])

The result is a Python ``float``: ``0.0`` strictly inside all bounds and
negative infinity otherwise, including exactly on a boundary. There is no
implicit "last constructed fitter" prior. Constructor bounds and percentile
lists are copied so later changes to the supplied containers do not affect
another fitter.
