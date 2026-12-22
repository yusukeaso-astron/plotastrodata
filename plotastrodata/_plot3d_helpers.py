"""Private validation, surface construction and export helpers for plot3d.

plot3d imports Plotly and scikit-image on demand and passes them to the helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import numpy as np

from plotastrodata import _lazy_types as _types
from plotastrodata._type_utils import (
    PathInput,
    RealScalar,
    RealSequence,
    _normalize_float,
)
from plotastrodata._validation_utils import (
    _is_finite_real_scalar,
    _is_uniform_spacing,
    _require_positive_real_scalar,
)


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
    _require_positive_real_scalar(sigma, 'Wall sigma')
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
    _require_positive_real_scalar(d.sigma, 'sigma')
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
