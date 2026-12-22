"""Private sampler setup, likelihood, convergence and Gaussian calculations."""
from collections.abc import Callable
from importlib import import_module
from types import ModuleType

import numpy as np

from plotastrodata._type_utils import (
    FloatInput,
    GaussianShape,
    IntegerScalar,
    RealSequence,
    _normalize_float,
)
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
