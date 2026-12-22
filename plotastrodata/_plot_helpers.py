"""Private plotting validation, channel preparation and 3D surface helpers.

Dependencies flow from plot_utils into this module, never back into plot_utils.
Matplotlib, Plotly and scikit-image remain deferred until their use.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Literal

import numpy as np

from plotastrodata._type_utils import (
    FloatInput,
    IntegerScalar,
    PathInput,
    RealScalar,
    RealSequence,
    _normalize_float,
)
from plotastrodata._validation_utils import (
    _is_finite_real_scalar,
    _is_positive_real_scalar,
    _is_uniform_spacing,
    _is_zero_dimensional_array,
    _require_integer,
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


def _positive_noise(value: Any, name: str) -> None:
    if not _is_positive_real_scalar(value):
        raise ValueError(f'{name} must be a finite positive scalar noise level.')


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


# 3D validation, surface construction and export.


def _surface_levels(levels: RealSequence) -> np.ndarray:
    values = np.asarray(levels)
    if (values.ndim != 1 or values.size == 0
            or values.dtype.kind not in 'iuf'
            or not np.all(np.isfinite(values))
            or np.unique(values).size != values.size):
        raise ValueError('Isosurface levels must be a nonempty finite,'
                         ' distinct real sequence.')
    return values


def _surface_opacity(alpha: RealScalar) -> None:
    if not _is_finite_real_scalar(alpha) or not 0 <= alpha <= 1:
        raise ValueError('Isosurface alpha must be finite and between 0 and 1.')


def _surface_grid(grid: np.ndarray | None, size: int, name: str) -> None:
    """Require a matching 1D grid with uniform spacing relative to its first interval."""
    if grid is None or np.ndim(grid) != 1 or len(grid) != size or size < 2:
        raise ValueError('plot3d requires at least two matching'
                         f' {name} coordinates.')
    steps = np.diff(grid)
    if (not np.all(np.isfinite(grid)) or steps[0] == 0
            or not _is_uniform_spacing(steps, steps[0])):
        raise ValueError('plot3d requires a finite, uniformly spaced'
                         f' {name} grid.')


def _surface_mesh(measure: ModuleType, volume: np.ndarray,
                  threshold: RealScalar
                  ) -> tuple[np.ndarray, np.ndarray] | None:
    # Boundary levels and constant volumes do not define an interior surface.
    if not np.min(volume) < threshold < np.max(volume):
        return None
    try:
        vertices, simplices, _, _ = measure.marching_cubes(volume, threshold)
    except RuntimeError as exc:
        if 'No surface found' not in str(exc):
            raise
        return None
    return vertices, simplices


def _plotly_values(value: Any, *, exporting: bool = False) -> Any:
    """Convert generated Plotly payloads only at return/export boundaries.

    Public results preserve arrays and extended precision. HTML export uses
    a separate payload with longdouble values narrowed to float64, which
    Plotly's JSON encoder supports. Never apply this to generic user data.
    """
    if isinstance(value, dict):
        return {k: _plotly_values(v, exporting=exporting)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plotly_values(v, exporting=exporting) for v in value]
    if isinstance(value, np.ndarray):
        if exporting and value.dtype == np.dtype(np.longdouble):
            return value.astype(float)
        return value
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.floating):
        return float(value) if exporting else _normalize_float(value)
    return value


def _plot_on_wall(d: _types.AstroData, x: np.ndarray,
                  y: np.ndarray, v: np.ndarray,
                  measure: ModuleType, datalist: list[dict[str, Any]],
                  sign: Literal[-1, 1], axis: Literal[0, 1, 2],
                  **kwargs: Any) -> None:
    dx, dy, dv = x[1] - x[0], y[1] - y[0], v[1] - v[0]
    s, ds = [x, y, v], [dx, dy, dv]
    if kwargs == {}:
        return

    match axis:
        case 2:
            shape = np.shape(d.data[:, :, 0])
        case 1:
            shape = np.shape(d.data[:, 0, :])
        case 0:
            shape = np.shape(d.data[0, :, :])
    if 'data' not in kwargs:
        raise ValueError('Each wall map requires a data array.')
    if np.shape(kwargs['data']) != shape:
        raise ValueError(
            'The shape of the 2D wall data must match the corresponding '
            f'3D data plane; got {np.shape(kwargs["data"])} and {shape}.')

    _kw = {'levels': [3, 6, 12, 24, 48, 96, 192, 384],
           'sigma': 'hist', 'cmap': 'Jet', 'alpha': 0.3}
    _kw.update(kwargs)
    volume = np.array(_kw['data'], copy=True)
    if volume.dtype.kind not in 'iuf':
        raise ValueError('Wall data must be real numeric arrays.')
    levels = _surface_levels(_kw['levels'])
    cmap = _kw['cmap']
    alpha = _kw['alpha']
    _surface_opacity(alpha)

    from plotastrodata.noise_utils import estimate_rms

    sigma = estimate_rms(data=volume, sigma=_kw['sigma'])
    _positive_noise(sigma, 'Wall sigma')
    volume[~np.isfinite(volume)] = 0
    a = int(sign == -1)
    b = int(sign == 1)
    volume = np.moveaxis([volume * a, volume * b], 0, axis)
    if d.dx < 0:
        volume = volume[:, :, ::-1]
    if d.dy < 0:
        volume = volume[:, ::-1, :]
    if d.dv < 0:
        volume = volume[::-1, :, :]
    for lev in levels:
        surface = _surface_mesh(measure, volume, lev * sigma)
        if surface is None:
            continue
        vertices, simplices = surface
        Xg, Yg, Zg = [t[0] + i * dt for t, i, dt
                      in zip(s, vertices.T[::-1], ds)]
        match axis:
            case 2:
                Xg = Xg * 0 + (x[-1] if sign == 1 else x[0])
            case 1:
                Yg = Yg * 0 + (y[-1] if sign == 1 else y[0])
            case 0:
                Zg = Zg * 0 + (v[-1] if sign == 1 else v[0])
        i, j, k = simplices.T
        mesh2d = dict(type='mesh3d', x=Xg, y=Yg, z=Zg,
                      i=i, j=j, k=k,
                      intensity=Zg * 0 + lev,
                      colorscale=cmap, reversescale=False,
                      cmin=np.min(levels),
                      cmax=np.max(levels),
                      opacity=alpha, name='', showscale=False)
        datalist.append(mesh2d)


@dataclass(frozen=True)
class _SurfaceCube:
    """Private finite plotting volume with ascending coordinates and spacings.
    """
    volume: np.ndarray
    x: np.ndarray
    y: np.ndarray
    v: np.ndarray
    dx: RealScalar
    dy: RealScalar
    dv: RealScalar


def _prepare_surface_cube(d: _types.AstroData) -> _SurfaceCube:
    """Validate and orient a private volume without changing processed data.
    """
    if not isinstance(d.data, np.ndarray) or d.data.ndim != 3 or d.data.dtype.kind not in 'iuf':
        raise ValueError('plot3d() requires one real 3D spectral cube'
                         ' with at least two samples per axis.')
    for grid, size, name in zip((d.v, d.y, d.x), d.data.shape, ('v', 'y', 'x')):
        _surface_grid(grid, size, name)
    _positive_noise(d.sigma, 'sigma')
    volume = np.array(d.data, copy=True)
    x, y, v = d.x, d.y, d.v
    dx, dy, dv = d.dx, d.dy, d.dv
    volume[~np.isfinite(volume)] = 0
    if dx < 0:
        x, dx, volume = x[::-1], -dx, volume[:, :, ::-1]
    if dy < 0:
        y, dy, volume = y[::-1], -dy, volume[:, ::-1, :]
    if dv < 0:
        v, dv, volume = v[::-1], -dv, volume[::-1, :, :]
    return _SurfaceCube(volume, x, y, v, dx, dy, dv)


def _surface_traces(measure: ModuleType, cube: _SurfaceCube,
                    levels: np.ndarray, sigma: RealScalar,
                    cmap: str, alpha: RealScalar) -> list[dict[str, Any]]:
    """Build paired isosurface meshes and triangle-edge traces in data units.
    """
    volume = cube.volume
    x, y, v = cube.x, cube.y, cube.v
    dx, dy, dv = cube.dx, cube.dy, cube.dv
    s, ds = [x, y, v], [dx, dy, dv]
    data = []
    for lev in levels:
        surface = _surface_mesh(measure, volume, lev * sigma)
        if surface is None:
            continue
        vertices, simplices = surface
        Xg, Yg, Zg = [t[0] + i * dt for t, i, dt
                      in zip(s, vertices.T[::-1], ds)]
        i, j, k = simplices.T
        mesh = dict(type='mesh3d', x=Xg, y=Yg, z=Zg, i=i, j=j, k=k,
                    intensity=Zg * 0 + lev,
                    colorscale=cmap, reversescale=False,
                    cmin=np.min(levels), cmax=np.max(levels),
                    opacity=alpha, name='', showscale=False)
        data.append(mesh)
        Xe, Ye, Ze = [], [], []
        for t in vertices[simplices]:
            Xe += [x[0] + dx * t[k % 3][2] for k in range(4)] + [None]
            Ye += [y[0] + dy * t[k % 3][1] for k in range(4)] + [None]
            Ze += [v[0] + dv * t[k % 3][0] for k in range(4)] + [None]
        lines = dict(type='scatter3d', x=Xe, y=Ye, z=Ze,
                     mode='lines', opacity=0.04, visible=True,
                     name='', line=dict(color='rgb(0,0,0)', width=1))
        data.append(lines)

    return data


def _export_plot3d(go: ModuleType, data: list[dict[str, Any]],
                   layout: dict[str, Any], outname: PathInput,
                   show: bool) -> None:
    """Write HTML using a separate payload that narrows extended precision."""
    fig = go.Figure(data=_plotly_values(data, exporting=True),
                    layout=_plotly_values(layout, exporting=True))
    path = Path(outname)
    if path.suffix.lower() != '.html':
        path = path.with_name(path.name + '.html')
    fig.write_html(file=str(path), auto_open=show, auto_play=False)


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
