Multicore MCMC fitting
======================

This example uses four worker processes to evaluate the likelihood for
one fit. Save the following code as ``example_multicore.py``.

.. literalinclude:: ../example_multicore.py
   :language: python
   :caption: example_multicore.py

Run the script from a terminal in the same directory.

.. code-block:: console

   $ python example_multicore.py

How the fit runs
----------------

1. Python loads the module-level function ``logl(p)``. It describes three
   independent Gaussian parameters centered at zero with standard deviations
   of 1, 2 and 4. Creating a 32 × 32 × 32 mesh simulates extra work on each
   evaluation. The result is discarded, so the likelihood stays the same.
2. The parent process calls ``main()`` and creates an ``EmceeCorner`` instance.
   Each worker starts a fresh Python interpreter using ``spawn``. Defining
   ``logl`` at module level makes it importable. The ``__main__`` guard
   prevents workers from starting another fit.
3. With 30 walkers per parameter, 90 walkers each take 11,000 steps.
   The first 1,000 steps are discarded for the percentile summaries.
   The script prints the highest-probability point and the 16th, 50th and
   84th percentiles. Expect medians near zero and the outer percentiles
   near (−1, −2, −4) and (1, 2, 4).

Comparing worker counts
-----------------------

On macOS or Linux, run ``time python example_multicore.py`` and record the
elapsed time. Change only ``ncores=4`` to ``ncores=1`` and run it again.
Keeping ``seed=42`` and the sampling settings fixed makes the runs comparable.
One worker runs without a process pool. Startup and communication can
outweigh the benefit of parallel evaluation for inexpensive likelihoods.

See :doc:`fitting` for details on reproducibility and running independent fits.
