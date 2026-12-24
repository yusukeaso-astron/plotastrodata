"""Check the multicore example with a short, reproducible MCMC run."""

import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

# Make the example importable from tests/ and in spawned workers.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from example_multicore import logl  # noqa: E402
from plotastrodata.fitting_utils import EmceeCorner  # noqa: E402


def _worker_logl(p, parent_pid):
    # Catch regressions that silently run the parallel fit in the parent.
    assert os.getpid() != parent_pid
    return logl(p)


def test_multicore_matches_serial():
    bounds = [[-5, 5], [-10, 10], [-20, 20]]
    serial = EmceeCorner(bounds=bounds, logl=logl, progressbar=False)
    parallel = EmceeCorner(bounds=bounds, progressbar=False,
                           logl=partial(_worker_logl, parent_pid=os.getpid()))

    for fitter, ncores in [(serial, 1), (parallel, 2)]:
        fitter.fit(nwalkersperdim=4, nsteps=40, nburnin=10,
                   seed=42, ncores=ncores)

    assert parallel.samples.shape == (30, 12, 3)
    assert parallel.lnp.shape == (30, 12)
    assert np.isfinite(parallel.lnp).all()
    for name in ('samples', 'lnp', 'popt', 'plow', 'pmid', 'phigh'):
        np.testing.assert_array_equal(getattr(parallel, name),
                                      getattr(serial, name), err_msg=name)


if __name__ == '__main__':
    test_multicore_matches_serial()
