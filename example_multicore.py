"""Run one MCMC fit with four worker processes.

Run from a terminal with python example_multicore.py. This simple Gaussian
is useful for checking the results. For such a cheap likelihood, worker
communication can take longer than evaluating the likelihood itself.
"""

import numpy as np


# Spawned workers must be able to import the likelihood by name.
def logl(p):
    x1, x2, x3 = p
    chi2 = x1**2 + (x2 / 2)**2 + (x3 / 4)**2
    # Artificial CPU load to simulate a more expensive model.
    np.meshgrid(np.arange(32), np.arange(32), np.arange(32))
    return -0.5 * chi2


def main():
    from plotastrodata.fitting_utils import EmceeCorner

    fitter = EmceeCorner(bounds=[[-5, 5], [-10, 10], [-20, 20]],
                         logl=logl, progressbar=True, percent=[16, 84])
    fitter.fit(nwalkersperdim=30, nsteps=11000,
               nburnin=1000, seed=42, ncores=4)
    print('Best fit:', fitter.popt)
    print('16th percentile:', fitter.plow)
    print('50th percentile:', fitter.pmid)
    print('84th percentile:', fitter.phigh)


# Workers import this file. Only the parent process should start the fit.
if __name__ == '__main__':
    main()
