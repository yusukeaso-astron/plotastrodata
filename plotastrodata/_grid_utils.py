"""Grid helpers shared by FITS I/O and other utilities without plotting imports."""
from typing import Any

import numpy as np


def isdeg(s: Any) -> bool:
    """Whether the given string means degree.

    Args:
        s (str): The string to be checked.

    Returns:
        bool: Whether the given string means degree.
    """
    if isinstance(s, str):
        return s.strip() in ['deg', 'DEG', 'degree', 'DEGREE']
    else:
        return False


def nearest_index(arr: np.ndarray, x: float = 0) -> int:
    """Get the index of the input arrary that gives a value nearest to
    the given value x. np.searchsorted() does not work with a descending
    array.

    Args:
        arr (np.ndarray): Sorted array.
        x (float, optional): Value to approach. Defaults to 0.

    Returns:
        int: The index that gives a value nearest to x.
    """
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
