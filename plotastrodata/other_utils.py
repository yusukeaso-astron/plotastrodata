from os import PathLike
from typing import Any

import numpy as np

from plotastrodata import _lazy_types as _types
from plotastrodata._type_utils import PathInput

__all__ = [
    'RGIxy',
    'RGIxyv',
    'close_figure',
    'to4dim',
]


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


def close_figure(fig: '_types.Figure',
                 savefig: dict | PathInput | None = None,
                 show: bool = False, tight: bool = True) -> None:
    """Save, show, and close the figure.

    If ``savefig`` is provided, the figure is saved with Matplotlib
    ``Figure.savefig``. Existing files with the same name are
    overwritten by Matplotlib. After optional saving/showing, the figure
    is closed with ``plt.close(fig)``.

    Default keyword values:
        Figure.savefig: ``bbox_inches='tight'`` and
        ``transparent=True``. Values in ``savefig`` override these
        defaults.

    Args:
        fig (Figure): Matplotlib figure to save, show, and close.
        savefig (dict, str, or os.PathLike, optional): For ``Figure.savefig``.
            Existing files may be overwritten, and the figure is closed
            after saving/showing. Defaults to None.
        show (bool, optional): True means doing plt.show(). Defaults to
            False.
        tight (bool, optional): True means doing fig.tight_layout().
            Defaults to True.
    """
    import matplotlib.pyplot as plt

    savefig0 = {'bbox_inches': 'tight', 'transparent': True}
    if tight:
        fig.tight_layout()
    if savefig is not None:
        s = ({'fname': savefig} if isinstance(savefig, (str, PathLike))
             else savefig)
        savefig0.update(s)
        fig.savefig(**savefig0)
    if show:
        plt.show()
    plt.close(fig)
