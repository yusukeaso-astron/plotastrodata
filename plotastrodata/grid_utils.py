"""Grid helpers shared by FITS I/O and other utilities without plotting imports."""
from typing import Any

import numpy as np

from plotastrodata import _lazy_types as _types
from plotastrodata._type_utils import IntegerScalar, RealScalar
from plotastrodata._validation_utils import _require_integer


def nearest_index(arr: np.ndarray, x: RealScalar = 0) -> int:
    """Get the index of the array value nearest to x.

    Ascending and descending arrays are supported. Ties select the first
    occurrence in array order.

    Args:
        arr (np.ndarray): Sorted array.
        x (RealScalar, optional): Value to approach. Defaults to 0.

    Returns:
        int: The index that gives a value nearest to x.
    """
    if (isinstance(x, (int, np.integer)) and isinstance(arr, np.ndarray)
            and arr.dtype.kind in 'iu'):
        # Python integers avoid wraparound and loss of precision at large values.
        return int(np.argmin(np.abs(arr.astype(object) - int(x))))
    return int(np.argmin(np.abs(arr - x)))


def trim(data: np.ndarray | None = None, x: np.ndarray | None = None,
         y: np.ndarray | None = None, v: np.ndarray | None = None,
         xlim: list[float | None] | None = None,
         ylim: list[float | None] | None = None,
         vlim: list[float | None] | None = None,
         pv: bool = False
         ) -> tuple[np.ndarray | None, list[np.ndarray | None]]:
    """Trim 2D or 3D data by given coordinates and their limits.

    Singleton axes are squeezed before selecting spatial/spectral axes.
    Data that squeeze to a scalar are rejected; data=None trims grids only.

    Args:
        data (np.ndarray, optional): 2D or 3D array. Defaults to None.
        x (np.ndarray, optional): 1D array. Defaults to None.
        y (np.ndarray, optional): 1D array. Defaults to None.
        v (np.ndarray, optional): 1D array. Defaults to None.
        xlim (list, optional): [xmin, xmax]. Defaults to None.
        ylim (list, optional): [ymin, ymax]. Defaults to None.
        vlim (list, optional): [vmin, vmax]. Defaults to None.

    Returns:
        tuple: Trimmed (data, [x,y,v]). An axis is left untrimmed when
        its limit is None or contains None.
    """
    def get_bounds(arr: np.ndarray | None,
                   lim: list[float | None] | None
                   ) -> tuple[np.ndarray | None, int, int | None]:
        if arr is None or lim is None or None in lim:
            return arr, 0, None
        lo = nearest_index(arr, max(np.min(arr), np.min(lim)))
        hi = nearest_index(arr, min(np.max(arr), np.max(lim)))
        lo, hi = sorted((lo, hi))
        return arr[lo:hi + 1], lo, hi + 1

    xout, i0, i1 = get_bounds(x, xlim)
    yout, j0, j1 = get_bounds(y, ylim)
    vout, k0, k1 = get_bounds(v, vlim)

    if data is None:
        return None, [xout, yout, vout]

    d = np.squeeze(data)

    if d.ndim == 0:
        raise ValueError('data must be a 2D or 3D array, not a scalar.')

    if d.ndim == 2:
        if pv:
            j0, j1 = k0, k1
        dataout = d[j0:j1, i0:i1]
    else:
        d = np.moveaxis(d, [-3, -2, -1], [0, 1, 2])
        d = d[k0:k1, j0:j1, i0:i1]
        d = np.moveaxis(d, [0, 1, 2], [-3, -2, -1])
        dataout = d

    return dataout, [xout, yout, vout]


def to4dim(data: np.ndarray) -> np.ndarray:
    """Change a 2D, 3D, or 4D array to a 4D array.

    Args:
        data (np.ndarray): Input data. 2D, 3D, or 4D.

    Returns:
        np.ndarray: Output 4D array.
    """
    ndim = np.ndim(data)
    if ndim not in [2, 3, 4]:
        raise ValueError('data must be a 2D, 3D, or 4D array.')
    if ndim == 2:
        d = np.array([[data]])
    elif np.ndim(data) == 3:
        d = np.array([data])
    else:
        d = np.array(data)
    return d


def RGIxy(y: np.ndarray, x: np.ndarray, data: np.ndarray,
          yxnew: tuple[np.ndarray, np.ndarray] | list[np.ndarray]
          | np.ndarray | None = None, **kwargs: Any
          ) -> '_types.RGI | list[_types.RGI] | list[list[_types.RGI]] | np.ndarray':
    """RGI for x and y at each channel.

    Default keyword values:
        RegularGridInterpolator: ``bounds_error=False``,
        ``fill_value=np.nan``, and ``method='linear'``. User-supplied
        keyword arguments override these values.

    Args:
        y (np.ndarray): 1D array. Second coordinate.
        x (np.ndarray): 1D array. First coordinate.
        data (np.ndarray): 2D, 3D, or 4D array.
        yxnew (tuple, list, or np.ndarray, optional): (ynew, xnew), where
            ynew and xnew are 1D or 2D arrays. Defaults to None.

    Returns:
        RGI or list or np.ndarray: Without evaluation coordinates, an
        interpolator or a (possibly nested) list of interpolators. Otherwise,
        the interpolated array.
    """
    if np.ndim(data) not in [2, 3, 4]:
        raise ValueError('data must be a 2D, 3D, or 4D array.')

    from scipy.interpolate import RegularGridInterpolator as RGI

    _kw = {'bounds_error': False, 'fill_value': np.nan,
           'method': 'linear'}
    _kw.update(kwargs)
    c4d = to4dim(data)
    c4d[np.isnan(c4d)] = 0
    f = [[RGI((y, x), c2d, **_kw)
          for c2d in c3d] for c3d in c4d]
    if yxnew is None:
        if len(f) == 1:
            f = f[0]
        if len(f) == 1:
            f = f[0]
        return f
    else:
        return np.squeeze([[f2d(tuple(yxnew)) for f2d in f3d] for f3d in f])


def RGIxyv(v: np.ndarray, y: np.ndarray, x: np.ndarray, data: np.ndarray,
           vyxnew: tuple[np.ndarray, np.ndarray, np.ndarray]
           | list[np.ndarray] | np.ndarray | None = None,
           **kwargs: Any) -> '_types.RGI | list[_types.RGI] | np.ndarray':
    """RGI in the x-y-v space.

    Default keyword values:
        RegularGridInterpolator: ``bounds_error=False``,
        ``fill_value=np.nan``, and ``method='linear'``. User-supplied
        keyword arguments override these values.

    Args:
        v (np.ndarray): 1D array. Third coordinate.
        y (np.ndarray): 1D array. Second coordinate.
        x (np.ndarray): 1D array. First coordinate.
        data (np.ndarray): 3D or 4D array.
        vyxnew (tuple, list, or np.ndarray, optional): (vnew, ynew, xnew),
            where vnew, ynew, and xnew are 1D or 2D arrays. Defaults to None.

    Returns:
        RGI or list or np.ndarray: Without evaluation coordinates, an
        interpolator or a list of interpolators. Otherwise, the interpolated
        array.
    """
    if np.ndim(data) not in [3, 4]:
        raise ValueError('data must be a 3D or 4D array.')

    from scipy.interpolate import RegularGridInterpolator as RGI

    _kw = {'bounds_error': False, 'fill_value': np.nan,
           'method': 'linear'}
    _kw.update(kwargs)
    c4d = to4dim(data)
    c4d[np.isnan(c4d)] = 0
    f = [RGI((v, y, x), c3d, **_kw) for c3d in c4d]
    if vyxnew is None:
        if len(f) == 1:
            f = f[0]
        return f
    else:
        return np.squeeze([f3d(tuple(vyxnew)) for f3d in f])


def filled2d(data: np.ndarray, x: np.ndarray, y: np.ndarray,
             n: IntegerScalar = 1,
             **kwargs: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill 2D data, 1D x, and 1D y by a factor of n using RGI.

    Args:
        data (np.ndarray): 2D or 3D array.
        x (np.ndarray): 1D array.
        y (np.ndarray): 1D array.
        n (int or np.integer, optional): How many times more the new grid is.
            Must be a positive integer; booleans, floats, and arrays are
            rejected. Defaults to 1.

    Returns:
        tuple: The interpolated (data, x, y).
    """
    _require_integer(n, 'n')
    xnew = np.linspace(x[0], x[-1], n * (len(x) - 1) + 1)
    ynew = np.linspace(y[0], y[-1], n * (len(y) - 1) + 1)
    d = RGIxy(y, x, data, np.meshgrid(ynew, xnew, indexing='ij'),
              **kwargs)
    return d, xnew, ynew
