"""Private sampler setup, likelihood callbacks and convergence calculations."""
from collections.abc import Callable
from importlib import import_module
from types import ModuleType

import numpy as np

from plotastrodata._type_utils import FloatInput, IntegerScalar
from plotastrodata._validation_utils import _require_integer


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

