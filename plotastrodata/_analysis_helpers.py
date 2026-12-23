"""Validation and input preparation for analysis and data loading."""
import numbers
from functools import wraps
from typing import Any, Callable, ParamSpec, TypeVar

import numpy as np

from plotastrodata._type_utils import (
    FloatScalar,
    Position,
    RealScalar,
    _normalize_float,
)
from plotastrodata._validation_utils import (
    _is_finite_real_scalar,
    _is_positive_real_scalar,
    _is_uniform_spacing,
    _is_zero_dimensional_array,
)


def _validate_moment_cube(data: np.ndarray, v: np.ndarray,
                          sigma: RealScalar, dv: RealScalar) -> None:
    """Validate a moment cube and its velocity/noise metadata without coercion.

    Preserve input arrays and numerical precision. NaNs in data are allowed,
    but reject infinities, unsuitable shapes, noise, and velocity spacing.
    """
    if not isinstance(data, np.ndarray):
        raise TypeError('moment requires data to be a NumPy array.')
    if (data.ndim != 3 or 0 in data.shape
            or data.dtype.kind not in 'iuf'
            or np.any(np.isinf(data))):
        raise ValueError('moment requires a nonempty real 3D cube'
                         ' without infinities.')
    if not isinstance(v, np.ndarray):
        raise TypeError('moment requires v to be a NumPy array.')
    if (v.ndim != 1 or v.size != data.shape[0]
            or v.dtype.kind not in 'iuf'
            or not np.all(np.isfinite(v))):
        raise ValueError('v must be a finite real 1D grid matching'
                         ' the number of channels.')
    if not _is_positive_real_scalar(sigma):
        raise ValueError('moment requires finite positive scalar sigma.')
    if not _is_finite_real_scalar(dv) or dv == 0:
        raise ValueError('moment requires finite nonzero scalar dv.')
    if v.size > 1:
        steps = np.diff(v.astype(np.result_type(v.dtype, float)))
        if (not (np.all(steps > 0) or np.all(steps < 0))
                or not _is_uniform_spacing(steps, steps[0])
                or not _is_uniform_spacing(np.abs(steps), abs(dv))):
            raise ValueError('v must be monotonic and uniformly spaced'
                             ' with spacing magnitude abs(dv).')


def _validate_moment_inputs(data: np.ndarray, v: np.ndarray,
                            sigma: RealScalar, dv: RealScalar,
                            vmask: np.ndarray | None,
                            threshold_cube: RealScalar,
                            threshold_mom0: RealScalar) -> np.ndarray:
    """Validate moment inputs and return a nonempty Boolean channel mask.

    Check the cube before thresholds and selection, preserving validation
    order and error messages. Return a supplied mask unchanged, or a new
    all-True mask when omitted. Inputs and their dtypes are unchanged.
    """
    _validate_moment_cube(data, v, sigma, dv)
    for name, value in (('threshold_cube', threshold_cube),
                        ('threshold_mom0', threshold_mom0)):
        if not _is_finite_real_scalar(value) or value < 0:
            raise ValueError(f'{name} must be a finite nonnegative'
                             ' real scalar.')
    if vmask is None:
        vmask = np.ones(v.size, dtype=bool)
    elif not isinstance(vmask, np.ndarray):
        raise TypeError('vmask must be a NumPy Boolean array or None.')
    if (vmask.dtype.kind != 'b' or vmask.shape != v.shape
            or not np.any(vmask)):
        raise ValueError('vmask must be a 1D Boolean array matching v'
                         ' and selecting at least one channel.')

    return vmask


def _profile_ellipses(ellipse: Any, nprof: int) -> np.ndarray:
    """Prepare one ellipse per profile without changing supplied array dtypes."""
    if ellipse is None:
        ellipses = np.zeros((nprof, 3))
    else:
        ellipses = np.asarray(ellipse)
        if ellipses.shape == (3,):
            ellipses = np.broadcast_to(ellipses, (nprof, 3))
        elif ellipses.shape != (nprof, 3):
            raise ValueError('ellipse must be one [major, minor, pa] triple'
                             ' or exactly one triple per position.')
        if (ellipses.dtype.kind not in 'iuf'
                or not np.all(np.isfinite(ellipses))
                or np.any(ellipses[:, :2] < 0)):
            raise ValueError('ellipse values must be finite real numbers'
                             ' with nonnegative major and minor sizes.')
    return ellipses


def _quadrant_axis(axis: np.ndarray) -> tuple[np.ndarray, int]:
    """Build the symmetric interpolation axis and locate its zero."""
    if len(axis) < 2:
        raise ValueError('quadrantmean requires at least two pixels per axis.')
    if axis[1] < axis[0]:
        axis = axis[::-1]
    step = axis[1] - axis[0]
    n = int(np.ceil(np.max(np.abs(axis)) / step))
    return np.linspace(-n, n, 2 * n + 1) * step, n


_MethodArgs = ParamSpec('_MethodArgs')
_MethodResult = TypeVar('_MethodResult')


def _need_multipixels(method: Callable[_MethodArgs, _MethodResult]
                      ) -> Callable[_MethodArgs, _MethodResult]:
    @wraps(method)
    def wrapper(*args: _MethodArgs.args, **kwargs: _MethodArgs.kwargs
                ) -> _MethodResult:
        cls = args[0] if args else kwargs['self']
        singlepixel = cls.dx is None or cls.dy is None
        if singlepixel:
            raise ValueError(f'{method.__name__}() requires at least'
                             ' two x and y pixels.')
        return method(*args, **kwargs)
    return wrapper


def _is_data_list(value: Any) -> bool:
    if not isinstance(value, list):
        return False
    c0 = any(a is not None for a in value)
    c1 = all(a is None or isinstance(a, np.ndarray) for a in value)
    return c0 and c1


def _as_list(value: Any, n: int, isbeam: bool = False) -> Any:
    if isbeam:
        return [value] * n if np.ndim(value) == 1 else value
    else:
        return value if isinstance(value, list) else [value] * n


def _scalar_if_single(value: Any, n: int) -> Any:
    return value[0] if n == 1 else value


def _get_gridsep(axis: np.ndarray | None
                 ) -> int | FloatScalar | None:
    """Return grid spacing as a Python scalar, preserving extended precision."""
    if axis is None or len(axis) <= 1:
        return None
    spacing = axis[1] - axis[0]
    return (int(spacing)
            if isinstance(spacing, np.integer)
            else _normalize_float(spacing))


_Grid = list[np.ndarray | None]


def _validate_shared_grid(expected_grid: _Grid, actual_grid: _Grid,
                          dataset: int) -> None:
    """Require matching processed grids, including missing axes
    (rtol=1e-7, atol=0).
    """
    for name, expected, actual in zip(('x', 'y', 'v'),
                                      expected_grid, actual_grid):
        same = expected is None and actual is None
        if expected is not None and actual is not None:
            same = (expected.shape == actual.shape
                    and np.allclose(expected, actual,
                                    rtol=1e-7, atol=0))
        if not same:
            raise ValueError(f'Dataset {dataset} has a different'
                             f' processed {name} grid; datasets'
                             ' in one AstroData must share'
                             ' coordinate grids.')


def _prepare_positions(poslist: Position | list[Position]
                       | tuple[Position, ...]
                       ) -> list[Position] | tuple[Position, ...] | np.ndarray:
    """Prepare a position collection without coercing mixed inputs or scalars."""
    def is_pair(value: Any) -> bool:
        return (isinstance(value, (list, tuple, np.ndarray))
                and not _is_zero_dimensional_array(value)
                and len(value) == 2
                and all(isinstance(v, (numbers.Real, np.integer, np.floating))
                        for v in value))

    if isinstance(poslist, str):
        poslist = [poslist]
    elif (isinstance(poslist, (list, tuple, np.ndarray))
          and not _is_zero_dimensional_array(poslist)):
        # Test elements without converting a mixed collection to an array.
        if is_pair(poslist):
            poslist = [poslist]
    else:
        raise ValueError('Each position must be a string or a numeric pair.')
    for position in poslist:
        if not isinstance(position, str) and not is_pair(position):
            raise ValueError('Each numeric position must contain'
                             ' two real scalars.')
    return poslist
