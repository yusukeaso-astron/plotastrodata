"""Private plotting validation, coordinate ticks and panel layout.

Dependencies flow from plot_utils into this module, never back into plot_utils.
Matplotlib imports remain deferred until their use.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np

from plotastrodata._type_utils import (
    FloatInput,
    IntegerScalar,
    RealScalar,
    RealSequence,
)
from plotastrodata._validation_utils import (
    _is_finite_real_scalar,
    _is_positive_real_scalar,
    _is_uniform_spacing,
    _is_zero_dimensional_array,
    _require_integer,
    _require_positive_real_scalar,
)
from plotastrodata.coord_utils import (
    _getframe,
    get_hmdm,
    get_min,
    get_sec,
    xy2coord,
)
from plotastrodata.grid_utils import nearest_index
from plotastrodata import _lazy_types as _types

IndexOrArray = IntegerScalar | np.ndarray

# Channel selection and panel layout.


def _reform_grid(v: np.ndarray | None = None,
                 k0: int | None = None, k1: int | None = None,
                 vmin: float | None = None, vmax: float | None = None
                 ) -> np.ndarray | None:
    """Extend or cut the given 1D array based on the given range.

    Args:
        v (np.ndarray | None, optional): Input 1D array. Defaults to
            None.
        k0 (int | None, optional): How many channels are added before
            v[0]; the minus sign means extension. k0 has the priority
            over vmin. Defaults to None.
        k1 (int | None, optional): How many channels are added after
            v[-1]; the plus sign means extension. k1 has the priority
            over vmax. Defaults to None.
        vmin (float | None, optional): New minimum velocity. Defaults to
            None.
        vmax (float | None, optional): New maximum velocity. Defaults to
            None.

    Returns:
        np.ndarray: Extended or cut 1D array.
    """
    if v is None or len(v) <= 1:
        return v

    dv = v[1] - v[0]
    if k0 is None and vmin is not None:
        k0 = int(round((vmin - v[0]) / dv))
    if k0 is not None and k0 != 0:
        if k0 < 0:
            vpre = v[0] + dv * np.arange(k0, 0)
            v = np.concatenate((vpre, v))
        else:
            v = v[k0:]
    if k1 is None and vmax is not None:
        k1 = int(round((vmax - v[-1]) / dv))
    if k1 is not None and k1 != 0:
        if k1 > 0:
            vpost = v[-1] + dv * np.arange(1, k1 + 1)
            v = np.concatenate((v, vpost))
        else:
            v = v[:len(v) + k1]
    return v


def _reform_data(c: np.ndarray, v_in: np.ndarray | None,
                 nv: int, v_org: np.ndarray | None = None,
                 vskip: int = 1) -> np.ndarray:
    """Skip and fill channels with nan.

    Args:
        c (np.ndarray): The input 2D or 3D arrays.
        v_in (np.ndarray): The input velocity 1D array.
        nv (int): The number of channels with a label.
        v (np.ndarray, optional): The velocity 1D array, including the
            channels with and without a label. Defaults to None.
        vskip (int, optional): How many channels are skipped. Defaults
            to 1.

    Returns:
        np.ndarray: 3D arrays skipped and filled with nan.
    """
    if v_org is None:
        return c

    ndim = np.ndim(c)
    if ndim not in [2, 3]:
        raise ValueError('c must be a 2D or 3D array.')

    if ndim == 2:
        d = np.full((nv, *np.shape(c)), c)
    elif v_in is not None:
        if len(v_in) < 2 or len(v_org) < 2:
            raise ValueError(
                '3D _reform_data() requires at least two v_in and v_org values.')
        dv_org = v_org[1] - v_org[0]
        dv_in = (v_in[1] - v_in[0]) * vskip
        k0 = nearest_index(v_org, v_in[0])
        k1 = nearest_index(v_org, v_in[-1])
        if np.abs(dv_in - dv_org) / dv_org < 0.01:
            d = c
        else:
            warnings.warn('Velocity resolution mismatch (>1%).'
                          ' The cube needs to be regridded'
                          ' outside plotastrodata.',
                          UserWarning)
            n_valid = k1 - k0
            d = [None] * n_valid
            for k in range(n_valid):
                k_tmp = nearest_index(v_in, v_org[k])
                diffvel = np.abs(v_in[k_tmp] - v_org[k])
                nearby = diffvel < dv_org * 0.5
                d[k] = c[k_tmp] if nearby else c[0] * np.nan
            d = np.array(d)
        if k0 > 0:
            prenan = np.full((k0, *np.shape(d)[1:]), np.nan)
            d = np.concatenate((prenan, d))
        d = d[::vskip]
    else:
        raise ValueError('3D _reform_data() requires v_in when v_org is given.')
    shape = np.shape(d)
    shape = (len(v_org) - shape[0], shape[1], shape[2])
    postnan = np.full(shape, np.nan)
    d = np.concatenate((d, postnan))
    return d


def _get_v(p: Any, v: RealSequence | None = None,
           restfreq: float | None = None,
           vskip: int = 1) -> np.ndarray:
    _require_integer(vskip, 'vskip')
    if p.fitsimage is not None and v is None:
        from plotastrodata.analysis_utils import AstroData

        p.read(d := AstroData(fitsimage=p.fitsimage,
                              restfreq=restfreq, sigma=None))
        v = d.v
    if v is None:
        v = np.array([0])
    v = np.asarray(v)
    if v.ndim != 1 or v.size == 0:
        raise ValueError('v must be a nonempty 1D sequence.')
    if len(v) > 1:
        lower = p.vmin if getattr(p, '_explicit_vmin', True) else np.min(v)
        upper = p.vmax if getattr(p, '_explicit_vmax', True) else np.max(v)
        start, stop = (lower, upper) if v[-1] > v[0] else (upper, lower)
        v = _reform_grid(v=v, vmin=start, vmax=stop)
        v = v[::vskip]
    if v.size == 0:
        raise ValueError('The velocity limits select no channels.')
    return v


def _get_nij2ch(nrows: IntegerScalar = 1, ncols: IntegerScalar = 1
                ) -> Callable[[IndexOrArray, IndexOrArray, IndexOrArray],
                              int | np.ndarray]:
    _require_integer(nrows, 'nrows')
    _require_integer(ncols, 'ncols')

    def nij2ch(n: IndexOrArray, i: IndexOrArray, j: IndexOrArray
               ) -> int | np.ndarray:
        result = n*nrows*ncols + i*ncols + j
        if any(isinstance(a, np.ndarray) for a in (n, i, j)):
            return np.asarray(result)
        return int(result)
    return nij2ch


def _get_ch2nij(nrows: IntegerScalar = 1, ncols: IntegerScalar = 1
                ) -> Callable[[IndexOrArray], tuple[int | np.ndarray,
                                                    int | np.ndarray,
                                                    int | np.ndarray]]:
    _require_integer(nrows, 'nrows')
    _require_integer(ncols, 'ncols')

    def ch2nij(ch: IndexOrArray) -> tuple[int | np.ndarray,
                                          int | np.ndarray,
                                          int | np.ndarray]:
        n = ch // (nrows*ncols)
        i = (ch - n*nrows*ncols) // ncols
        j = ch % ncols
        if isinstance(ch, np.ndarray):
            return np.asarray(n), np.asarray(i), np.asarray(j)
        return int(n), int(i), int(j)
    return ch2nij


def _get_vskipfill(nv: int, v_org: np.ndarray, vskip: int,
                   channelnumber: IntegerScalar | None
                   ) -> Callable[[np.ndarray, np.ndarray | None], np.ndarray]:
    """Return a 3D channel sampler, with shape (1, ny, nx) for a selection.

    nv and vskip must be positive integers. Selection accepts Python and
    NumPy integers, including negative indices, with normal bounds checking.
    """
    _require_integer(nv, 'nv')
    _require_integer(vskip, 'vskip')
    if channelnumber is not None and (
            isinstance(channelnumber, (bool, np.bool_))
            or not isinstance(channelnumber, (int, np.integer))):
        raise ValueError('channelnumber must be an integer or None.')

    def vskipfill(c: np.ndarray, v_in: np.ndarray | None) -> np.ndarray:
        c = _reform_data(c=c, v_in=v_in, nv=nv, v_org=v_org, vskip=vskip)
        if channelnumber is not None:
            c = c[channelnumber][np.newaxis]
        return c
    return vskipfill


@dataclass(frozen=True)
class _PanelLayout:
    """Channel selection and panel dimensions, before any figures are created."""
    v: np.ndarray
    nv: int
    nrows: int
    ncols: int
    npages: int
    nchan: int
    channelnumber: int | None
    animation: bool


def _plan_panels(v: np.ndarray, pv: bool, channelnumber: IntegerScalar | None,
                 nrows: int, ncols: int) -> _PanelLayout:
    """Select an animation channel or pad the velocity grid for complete pages."""
    nv = len(v)
    animation = isinstance(channelnumber, (int, np.integer))
    if channelnumber is not None:
        channelnumber = int(channelnumber)
        if not -nv <= channelnumber < nv:
            raise ValueError('channelnumber must be'
                             f'between {-nv} and {nv - 1}.')
        channelnumber %= nv
    if pv or len(v) == 1 or animation:
        nrows = ncols = npages = nchan = 1
    else:
        npages = int(np.ceil(nv / nrows / ncols))
        nchan = npages * nrows * ncols
        v = _reform_grid(v, k1=nchan - nv)
    return _PanelLayout(v, nv, nrows, ncols, npages, nchan,
                        channelnumber, animation)


def _create_panels(plan: _PanelLayout, fig: _types.Figure | None, ax: _types.Axes | None,
                   figsize: RealSequence, rmax: RealScalar, veldigit: int
                   ) -> tuple[list[_types.Figure], np.ndarray]:
    """Create shared axes and velocity labels, or reuse a supplied single panel.
    """
    import matplotlib.pyplot as plt

    internalfig = fig is None
    internalax = ax is None
    nrows, ncols = plan.nrows, plan.ncols
    nij2ch = _get_nij2ch(nrows=nrows, ncols=ncols)
    ch2nij = _get_ch2nij(nrows=nrows, ncols=ncols)
    axes = (np.empty(plan.nchan, dtype=object) if internalax
            else np.array([ax], dtype=object))
    need_vlabel = plan.nchan > 1 or plan.animation
    figs = []
    for ch in range(plan.nchan):
        n, i, j = ch2nij(ch)
        if n == len(figs):
            if internalfig:
                fig = plt.figure(figsize=figsize)
            figs.append(fig)
            if need_vlabel:
                fig.subplots_adjust(hspace=0, wspace=0,
                                    right=0.87, top=0.87)
        else:
            fig = figs[n]
        if internalax:
            sharex = axes[nij2ch(n, i - 1, j)] if i > 0 else None
            sharey = axes[nij2ch(n, i, j - 1)] if j > 0 else None
            axes[ch] = fig.add_subplot(nrows, ncols, i*ncols + j + 1,
                                       sharex=sharex, sharey=sharey)
        if need_vlabel and ch < plan.nv:
            vlabel = plan.v[ch if plan.channelnumber is None else plan.channelnumber]
            axes[ch].text(0.9 * rmax, 0.7 * rmax,
                          rf'${vlabel:.{veldigit}f}$', color='black',
                          backgroundcolor='white', zorder=20)
    return figs, axes


# Figure and axes preparation.


def _validate_figax(fig: _types.Figure | None, ax: _types.Axes | None) -> None:
    if (fig is None) != (ax is None):
        raise ValueError('Provide fig and ax together, or omit both.')
    if fig is not None and (not isinstance(fig, _types.Figure)
                            or not isinstance(ax, _types.Axes)
                            or ax.figure is not fig):
        raise ValueError('fig and ax must be a Figure and its own Axes.')


def _set_figax_plotprofile(fig: _types.Figure | None, ax: _types.Axes | None,
                           nrows: IntegerScalar, ncols: IntegerScalar,
                           nprof: int) -> tuple[_types.Figure, np.ndarray]:
    _validate_figax(fig, ax)
    _require_integer(ncols, 'ncols')
    _require_integer(nrows, 'nrows', minimum=0)
    nrows = (nprof + int(ncols) - 1) // int(ncols) if nrows == 0 else int(nrows)
    if nprof < 1 or nrows * ncols < nprof:
        raise ValueError('The subplot layout must have space'
                         ' for every profile.')
    if ax is not None:
        if nprof != 1:
            raise ValueError('An external fig/ax pair supports'
                             ' only one profile.')
        return fig, np.array([ax], dtype=object)
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6 * ncols, 3 * nrows))
    axes = np.empty(nprof, dtype=object)
    for i in range(nprof):
        axes[i] = fig.add_subplot(nrows, int(ncols), i + 1,
                                  sharex=None if i == 0 else axes[0])
    return fig, axes


# Coordinate ticks.


def _get_gridwidth(mode: Literal['ra', 'dec'], rmax: float, cos_dec: float
                   ) -> tuple[FloatInput, int]:
    if mode not in ('ra', 'dec'):
        raise ValueError("mode must be 'ra' or 'dec'.")
    _require_positive_real_scalar(rmax, 'rmax')
    if mode == 'ra' and not _is_positive_real_scalar(cos_dec):
        raise ValueError('cos_dec must be finite and positive for R.A.')
    # Length in the units of s for R.A. and " for Dec., respectively.
    length = 2 * rmax / (15 * cos_dec if mode == 'ra' else 1)
    p = np.floor(np.log10(length))
    b = length / 10**p
    if b <= 2:
        base, order = 5, p - 1
    elif b <= 4:
        base, order = 1, p
    else:
        base, order = 2, p
    return base * 10**order, int(order)


_AxisTicks = tuple[np.ndarray, np.ndarray, list[str]]


def _radec_ticks(center: str, frame_name: str, dec_center: RealScalar,
                 rmax: RealScalar, nticksminor: int
                 ) -> tuple[_AxisTicks, _AxisTicks]:
    """Build original-frame R.A./Dec. tick positions and labels.

    Round the tick grids around the unchanged center before any display swap.
    """
    def sky_at(xy: list | np.ndarray) -> str | list | np.ndarray:
        # Keep coordinate parsing helpers free of the frame prefix while
        # performing offsets in the supplied frame, not implicit ICRS.
        return _getframe(xy2coord(xy, center, frameorg=frame_name))[0]

    # Round tick locations, never the coordinate reference itself.
    on_min_scale = rmax >= 60.0

    def get_tickvalues(ticks: np.ndarray, mode: str, no_sec: bool
                       ) -> np.ndarray:
        xy = [np.zeros_like(ticks), ticks / 3600.]
        if mode == 'ra':
            xy.reverse()
        tickvalues = sky_at(xy)
        getter = get_min if no_sec else get_sec
        tickvalues = [getter(t, mode) for t in tickvalues]  # str
        tickvalues = np.array(tickvalues, dtype=float)
        # 8-digit precision for practical use.
        tickvalues = np.round(tickvalues, 8)
        return tickvalues

    units = {'ra': {'h': r'$^\mathrm{h}$',
                    'm': r'$^\mathrm{m}$',
                    's': r'.$\hspace{-0.4}^\mathrm{s}$'},
             'dec': {'d': r'$^{\circ}$',
                     'm': r'$^{\prime}$',
                     's': r'.$\hspace{-0.4}^{\prime\prime}$'}}
    # Zero declination needs a nonzero direction for its tick grid.
    sign_dec = -1 if dec_center < 0 else 1
    cos_dec = np.cos(np.radians(dec_center))
    intgrid = np.array([-3, -2, -1, 0, 1, 2, 3])

    def makegrid(mode: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
        second = float(get_sec(center, mode))
        no_sec = on_min_scale and (mode == 'dec')
        # gridwidth is a float like 2 x 10^order (arcsec).
        gridwidth, order = _get_gridwidth(mode, rmax, cos_dec)
        if no_sec:
            # Minute-only labels require whole-minute spacing; a 50-arcsec
            # step, for example, would truncate distinct ticks to one label.
            gridwidth = max(60., np.ceil(gridwidth / 60.) * 60.)
        decimals = str(max(-order, 0))
        # Offset a rounded grid from the unchanged center's seconds.
        rounded = round(second / gridwidth) * gridwidth
        factor = 15 * cos_dec if mode == 'ra' else sign_dec
        ticks = (intgrid * gridwidth - second + rounded) * factor
        ticksminor = np.linspace(ticks[0], ticks[-1], 6*nticksminor + 1)
        tickvalues = get_tickvalues(ticks, mode, no_sec)
        whole, frac = np.divmod(tickvalues, 1)
        u = units[mode]['m' if no_sec else 's']
        ticklabels = [f'{int(i):02d}{u}' + f'{j:.{decimals}f}'[2:]
                      for i, j in zip(whole % 60, frac)]
        return ticks, ticksminor, ticklabels

    xticks, xticksminor, xticklabels = makegrid('ra')
    yticks, yticksminor, yticklabels = makegrid('dec')
    i_ref = np.where(np.abs(xticks) < rmax)[0][-1]
    idx_top = -1 if sign_dec > 0 else 0
    j_ref = np.where(np.abs(yticks) < rmax)[0][idx_top]
    ra_hm = get_hmdm(sky_at([xticks[i_ref] / 3600., 0]), 'ra')
    dec_dm = get_hmdm(sky_at([0, yticks[j_ref] / 3600.]), 'dec')
    if on_min_scale:
        dec_dm = dec_dm.split('d')[0] + 'd'
    ra_hm = ra_hm.translate(str.maketrans(units['ra']))
    dec_dm = dec_dm.translate(str.maketrans(units['dec']))
    textpad = ' ' * 12  # To shift the tick label to left.
    xticklabels[i_ref] = ra_hm + xticklabels[i_ref] + textpad
    yticklabels[j_ref] = dec_dm + '\n' + yticklabels[j_ref]
    return ((xticks, xticksminor, xticklabels),
            (yticks, yticksminor, yticklabels))


# Overlay and image preparation.


def _overlay_values(value: Any, count: int, name: str
                    ) -> list | tuple | np.ndarray:
    """Broadcast scalars; require one sequence entry per position.

    Values are passed through without scalar normalization or dtype changes.
    A 0D array broadcasts its contained value, preserving the scalar dtype;
    sequence entries are not recursively unwrapped or converted.
    Empty positions produce no overlays, including when parameters are omitted.
    """
    if count == 0:
        return []
    if value is None:
        raise ValueError(f'{name} is required when positions are supplied.')
    if np.isscalar(value):
        return [value] * count
    if _is_zero_dimensional_array(value):
        return [value[()]] * count
    if np.ndim(value) != 1 or len(value) != count:
        raise ValueError(f'{name} must be a scalar or contain {count} values.')
    return value


def _image_edges(grid: np.ndarray, name: str
                 ) -> tuple[FloatInput, FloatInput]:
    """Get pixel edges using the first interval as the spacing reference.

    Intermediate scalars and input arrays retain their precision.
    """
    steps = np.diff(grid)
    if (not np.all(np.isfinite(grid)) or steps[0] == 0
            or not _is_uniform_spacing(steps, steps[0])):
        raise ValueError(f'RGB {name} coordinates must be finite'
                         ' and uniformly spaced.')
    return grid[0] - steps[0] / 2, grid[-1] + steps[0] / 2


# Logarithmic scales and colorbars.


def _log_limits(vmin: float, vmax: float) -> None:
    """Validate a finite, positive, increasing logarithmic range."""
    if not (_is_finite_real_scalar(vmin) and _is_finite_real_scalar(vmax)
            and 0 < vmin < vmax):
        raise ValueError('Logarithmic limits must be finite and satisfy'
                         ' 0 < vmin < vmax.')


def _validate_colorbar(cbformat: str, cbticks: RealSequence | None,
                       cbticklabels: list[str] | tuple[str, ...]
                       | np.ndarray | None, cblocation: str
                       ) -> np.ndarray | None:
    """Validate enabled colorbar options and prepare explicit tick positions."""
    import matplotlib as mpl

    if cblocation not in ('left', 'right', 'top', 'bottom'):
        raise ValueError('cblocation must be left, right,'
                         ' top, or bottom.')
    try:
        formatter = (mpl.ticker.StrMethodFormatter(cbformat)
                     if '{' in cbformat
                     else mpl.ticker.FormatStrFormatter(cbformat))
        formatter(1.)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise ValueError('cbformat must be a numeric printf-style'
                         ' or {x:...} format.') from exc
    if cbticks is not None:
        cbticks = np.asarray(cbticks)
        if cbticks.ndim != 1 or not np.all(np.isfinite(cbticks)):
            raise ValueError('cbticks must be a finite 1D sequence.')
    if (cbticklabels is not None
        and (cbticks is None or np.ndim(cbticklabels) != 1
             or len(cbticklabels) != len(cbticks))):
        raise ValueError('cbticklabels requires one label'
                         ' per explicit cbtick.')
    return cbticks
