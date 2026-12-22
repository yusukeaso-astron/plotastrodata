import numbers
import re
import warnings
from dataclasses import dataclass, field
from functools import wraps
from typing import Any, Callable, Literal, ParamSpec, TypedDict, TypeVar

import numpy as np
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as pydantic_dataclass

from plotastrodata import _lazy_types as _types
from plotastrodata._type_utils import (
    BeamInput,
    FloatInput,
    FloatScalar,
    GaussianShape,
    IntegerScalar,
    PathInput,
    Position,
    RealScalar,
    _internal_field,
    _normalize_float,
)
from plotastrodata._validated_types import ValidatedFloat
from plotastrodata._validation_utils import (
    _is_finite_real_scalar,
    _is_positive_real_scalar,
    _is_uniform_spacing,
    _is_zero_dimensional_array,
    _require_integer,
    _require_positive_real_scalar,
)
from plotastrodata.coord_utils import _getframe, coord2xy, rel2abs, xy2coord
from plotastrodata.fitting_utils import (
    EmceeCorner,
    gaussfit1d,
    gaussfit2d,
    gaussian2d,
    gaussian_deconvolve,
)
from plotastrodata.matrix_utils import Mfac, Mrot, dot2d
from plotastrodata.noise_utils import estimate_ranges, estimate_rms
from plotastrodata.grid_utils import (
    RGIxy, RGIxyv, filled2d, nearest_index, to4dim, trim,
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


def quadrantmean(data: np.ndarray, x: np.ndarray, y: np.ndarray,
                 quadrants: Literal['13', '24'] = '13'
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Take mean between 1st and 3rd (or 2nd and 4th) quadrants.

    Args:
        data (np.ndarray): 2D array.
        x (np.ndarray): 1D array. First coordinate.
        y (np.ndarray): 1D array. Second coordinate.
        quadrants (str, optional): '13' or '24'. Defaults to '13'.

    Returns:
        tuple: Averaged (data, x, y).
    """
    if np.ndim(data) != 2:
        raise ValueError('data must be a 2D array.')

    if quadrants not in ['13', '24']:
        raise ValueError("quadrants must be '13' or '24'.")

    xnew, nx = _quadrant_axis(x)
    ynew, ny = _quadrant_axis(y)
    if x[1] < x[0]:
        x, data = x[::-1], data[:, ::-1]
    if y[1] < y[0]:
        y, data = y[::-1], data[::-1, :]
    s = 1 if quadrants == '13' else -1
    from scipy.interpolate import RegularGridInterpolator as RGI

    f = RGI((y, s * x), data, bounds_error=False, fill_value=np.nan)
    datanew = f(np.meshgrid(ynew, xnew, indexing='ij'))
    datanew = (datanew + datanew[::-1, ::-1]) / 2.
    return datanew[ny:, nx:], xnew[nx:], ynew[ny:]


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


# Field aliases also describe the per-dataset forms used internally by plotting.
_T = TypeVar('_T')
_PerDataset = _T | list[_T]
_NoiseSpec = str | float | numbers.Number | None


class _Fit2DResult(TypedDict):
    popt: np.ndarray
    plow: np.ndarray
    pmid: np.ndarray
    phigh: np.ndarray
    model: np.ndarray
    residual: np.ndarray


class _GaussianDeconvolutionResult(TypedDict):
    deconvolved: GaussianShape | None
    deconvolution_status: Literal['success', 'unresolved',
                                  'missing_beam', 'unsupported_pv']


class _GaussFit2DResult(_GaussianDeconvolutionResult):
    popt: np.ndarray
    perr: np.ndarray
    model: np.ndarray
    residual: np.ndarray
    center: str | None


@dataclass
class AstroData():
    """Data to be processed and parameters for processing the data.

    Args:
        data (np.ndarray or array-like, optional): A single dataset.
            Nested numeric lists or tuples are converted to an array.
            Defaults to None.
        x (np.ndarray, optional): 1D array. Defaults to None.
        y (np.ndarray, optional): 1D array. Defaults to None.
        v (np.ndarray, optional): 1D array. Defaults to None.
        beam (np.ndarray, list, or tuple, optional): [bmaj, bmin, bpa].
            Defaults to [None, None, None].
        fitsimage (str or os.PathLike, optional): Input fits name.
            Defaults to None.
        Tb (bool, optional): True means the data array is brightness
            temperature. Defaults to False.
        sigma (float or str, optional): Noise level or method for
            measuring it. Defaults to 'hist'.
        center (str, optional): Text coordinates. 'common' means
            initialized value. Defaults to 'common'.
        restfreq (float, optional): Used for velocity and brightness
            temperature. Defaults to None.
        cfactor (float, optional): The data array is multiplied by
            cfactor. Defaults to 1.
        pvpa (float, optional): Position angle of the PV cut. Defaults
            to None.
        pv (bool, optional): True means the data array is a
            position-velocity diagram. Defaults to False.
        bunit (str, optional): The unit of the data array. Defaults to
            ''.
        dist (float or np.longdouble, optional): Distance factor used to
            scale spatial coordinates, recorded by AstroFrame.read. Defaults
            to 1.0. Changing this value alone does not rescale coordinates
            or beams. Extended-precision NumPy floats are preserved.

    Note:
        External use normally supplies one dataset. PlotAstroData also uses
        lists of arrays (with optional None placeholders) or FITS paths and
        per-dataset metadata lists internally. Initialization determines n;
        AstroFrame.read performs metadata expansion and loading later.
        Scalar and zero-dimensional datasets are rejected at initialization;
        shape/grid requirements are checked during subsequent processing.
        After a read with swapxy=True, data, x/y, and beam angles describe
        the exchanged axes. Analysis and FITS writing use the current axis
        order with their usual conventions; no swap history is retained.
    """
    data: np.ndarray | list[Any] | tuple[Any, ...] | None = None
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    v: np.ndarray | None = None
    beam: _PerDataset[BeamInput] = (None, None, None)
    fitsimage: _PerDataset[PathInput | None] = None
    Tb: _PerDataset[bool] = False
    sigma: _PerDataset[_NoiseSpec] = 'hist'
    center: _PerDataset[str | None] = 'common'
    restfreq: _PerDataset[RealScalar | None] = None
    cfactor: _PerDataset[RealScalar] = 1
    pvpa: _PerDataset[RealScalar | None] = None
    pv: _PerDataset[bool] = False
    bunit: _PerDataset[str | None] = ''
    dist: FloatScalar = 1.0
    dx: int | FloatScalar | None = _internal_field()
    dy: int | FloatScalar | None = _internal_field()
    dv: int | FloatScalar | None = _internal_field()
    n: int = field(init=False, repr=False, compare=False)
    fitsimage_org: _PerDataset[PathInput | None] = _internal_field()
    sigma_org: _PerDataset[_NoiseSpec] = _internal_field()
    beam_org: _PerDataset[BeamInput | None] = _internal_field()
    fitsheader: '_PerDataset[_types.Header | dict[str, Any] | None]' = _internal_field()

    def __post_init__(self) -> None:
        fits_values = (self.fitsimage if isinstance(self.fitsimage, list)
                       else [self.fitsimage])
        has_fits = any(a is not None for a in fits_values)
        if isinstance(self.data, list):
            has_data = any(a is not None for a in self.data)
        else:
            has_data = self.data is not None
        if has_fits and has_data:
            raise ValueError('Provide either data or fitsimage, not both.')
        if not has_fits and not has_data:
            raise ValueError('Either data or fitsimage must be given.')

        n = 0
        if has_fits:
            n = len(fits_values)
            self.data = None
        if has_data:
            if _is_data_list(self.data):
                n = len(self.data)
            else:
                self.data = np.asarray(self.data)
                n = 1
            datasets = self.data if _is_data_list(self.data) else [self.data]
            for i, data in enumerate(datasets):
                if data is not None and np.ndim(data) == 0:
                    raise ValueError(f'Dataset {i} must be an array '
                                     'with spatial axes, not a scalar'
                                     ' or zero-dimensional array.')
        self.n = n
        self.fitsimage_org = None
        self.sigma_org = None
        self.beam_org = None
        self.fitsheader = None

    def _binning_one(self, t: str, width: IntegerScalar) -> None:
        width = int(width)
        grid = getattr(self, t)
        if width == 1:
            return
        if grid is None:
            raise ValueError(f'Binning in the {t}-axis requires'
                             f' a {t} coordinate array.')

        dt = f'd{t}'
        sep = getattr(self, dt)
        if sep is None:
            warnings.warn(f'Skip binning in the {t}-axis because {dt} is None.',
                          UserWarning)
            return

        i = {'v': 1, 'y': 2, 'x': 3}[t]
        sizenew = self.size[i] // width
        self.size[i] = sizenew
        data = np.moveaxis(self.data, i, 0)
        dtype = (self.data.dtype
                 if self.data.dtype.kind in "fc"
                 else np.dtype(float))
        datanew = np.moveaxis(np.zeros(self.size, dtype=dtype), i, 0)
        grid_dtype = grid.dtype if grid.dtype.kind in "fc" else np.dtype(float)
        gridnew = np.zeros(sizenew, dtype=grid_dtype)
        for start in range(width):
            stop = start + sizenew * width
            datanew += data[start:stop:width]
            gridnew += grid[start:stop:width]
        self.data = np.moveaxis(datanew, 0, i) / width
        setattr(self, t, gridnew / width)
        spacing = sep * int(width)
        setattr(self, dt, int(spacing) if isinstance(spacing, np.integer)
                else _normalize_float(spacing))

    def _prepare_binning(self, width: list[IntegerScalar]
                         | tuple[IntegerScalar, ...] | np.ndarray
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validate and clamp bin widths, returning data, shape, and factors.

        Preparation reports clamped widths without changing public attributes.
        """
        if not 1 <= len(width) <= 3:
            raise ValueError('width must contain one to three positive integers.')
        for i, factor in enumerate(width):
            _require_integer(factor, f'width[{i}]')
        w = np.array([1] * (3 - len(width)) + list(width), dtype=int)
        if self.pv:
            w[1] = max(w[0], w[1])
            w[2] = 1
        data4d = to4dim(self.data)
        size = np.array(np.shape(data4d))
        if np.any(w > size[1:]):
            w = np.minimum(w, size[1:])
            ws = ', '.join([f'{s:d}' for s in w])
            print(f'width was changed to [{ws}].')
        return data4d, size, w

    def binning(self, width: list[IntegerScalar]
                | tuple[IntegerScalar, ...] | np.ndarray = [1, 1, 1]
                ) -> None:
        """Binning up neighboring pixels in the v, y, and x domain.

        Uses the current axis order, including after AstroFrame swaps x/y.
        PV mode continues to treat the vertical axis as velocity.

        Args:
            width (list, tuple, or np.ndarray, optional): Number of channels,
                y-pixels, and x-pixels for binning. Entries must be positive
                Python/NumPy integer scalars; booleans, floats, and
                array-valued entries are rejected. Defaults to [1, 1, 1].
        """
        data4d, size, w = self._prepare_binning(width)
        for axis, factor in zip(('v', 'y', 'x'), w):
            if factor > 1 and getattr(self, axis) is None:
                raise ValueError(f'Binning in the {axis}-axis requires'
                                 ' a coordinate array.')
        velocity_binning = (not self.pv and w[0] > 1) or (self.pv and w[1] > 1)
        if velocity_binning and isinstance(self.sigma, str):
            raise ValueError('Estimate sigma before velocity binning,'
                             ' or set sigma=None.')
        self.data = data4d
        if velocity_binning:
            width_v = w[1] if self.pv else w[0]
            if self.sigma is not None:
                print(f'sigma has been divided by sqrt({width_v:d})'
                      ' because of binning in the v-axis.')
                self.sigma = _normalize_float(self.sigma / np.sqrt(width_v))
        if (not self.pv and w[1] > 1) or w[2] > 1:
            print('Binning in the x- or y-axis does not update sigma.')
        self.size = size
        for t, ww in zip(['v', 'y', 'x'], w):
            self._binning_one(t, ww)
        self.data = np.squeeze(self.data)
        del self.size
        if self.pv:
            self.v = self.y
            self.dv = self.dy

    def centering(self, includexy: bool = True,
                  includev: bool = False,
                  **kwargs: Any) -> None:
        """Spatial regridding to set the center at (x,y,v)=(0,0,0).

        Args:
            includexy (bool, optional): Centering in the x and y
                directions at each channel. Defaults to True.
            includev (bool, optional): Centering in the v direction at
                each position. Defaults to False.

        With velocity-only centering, spectra are interpolated independently
        in spatial chunks to limit temporary memory. Floating and complex
        data retain their dtype, including extended precision; integer data
        produce floating-point output. Out-of-range samples are NaN.
        """
        if includexy:
            xnew = self.x - self.x[nearest_index(self.x)]
            ynew = self.y - self.y[nearest_index(self.y)]
        if includev:
            vnew = self.v - self.v[nearest_index(self.v)]
        if includexy and includev:
            self.data = RGIxyv(self.v, self.y, self.x, self.data,
                               np.meshgrid(vnew, ynew, xnew, indexing='ij'),
                               **kwargs)
            self.v, self.y, self.x = vnew, ynew, xnew
        elif includexy:
            self.data = RGIxy(self.y, self.x, self.data,
                              np.meshgrid(ynew, xnew, indexing='ij'),
                              **kwargs)
            self.y, self.x = ynew, xnew
        elif includev:
            from scipy.interpolate import RegularGridInterpolator as RGI

            nx, ny, nv = len(self.x), len(self.y), len(self.v)
            dtype = (self.data.dtype if self.data.dtype.kind in "fc"
                     else np.dtype(float))
            a = np.empty((ny, nx, nv), dtype=dtype)
            # Budget approximately 8 MiB for interpolation temporaries,
            # allowing eight widened arrays per spatial batch. The input and
            # output cubes are separate from this budget; at least one full
            # spectrum is required. Tile both axes, including very wide images,
            # without flattening (and potentially copying) a strided cube.
            itemsize = max(self.data.dtype.itemsize, np.dtype(float).itemsize)
            pixels = max(1, (8 * 1024**2) // (max(1, nv) * itemsize * 8))
            xstep = min(max(1, nx), pixels)
            ystep = max(1, pixels // xstep)
            for i in range(0, ny, ystep):
                for j in range(0, nx, xstep):
                    ys, xs = slice(i, i + ystep), slice(j, j + xstep)
                    f = RGI((self.v,), self.data[:, ys, xs], method='linear',
                            bounds_error=False, fill_value=np.nan)
                    a[ys, xs] = np.moveaxis(f(vnew), 0, -1)
            self.data = np.moveaxis(a, -1, 0)
            self.v = vnew
        else:
            print('No change because includexy=False and includev=False.')

    @_need_multipixels
    def circularbeam(self) -> None:
        """Make the beam circular by convolving with 1D Gaussian
        """
        if None in self.beam:
            raise ValueError('circularbeam() requires a complete beam.')

        bmaj, bmin, bpa = self.beam
        if not np.all(np.isfinite([bmaj, bmin, bpa])) or not 0 < bmin <= bmaj:
            raise ValueError('circularbeam requires finite beam values'
                             ' with major >= minor > 0.')
        if bmaj == bmin:
            return

        from scipy.signal import convolve

        self.rotate(-bpa)
        nx = len(self.x) if len(self.x) % 2 == 1 else len(self.x) - 1
        ny = len(self.y) if len(self.y) % 2 == 1 else len(self.y) - 1
        y = np.linspace(-(ny-1) / 2, (ny-1) / 2, ny) * np.abs(self.dy)
        g1 = np.exp(-4 * np.log(2) * y**2 / (bmaj**2 - bmin**2))
        e = np.sqrt(1 - bmin**2 / bmaj**2)
        g1 /= np.sqrt(np.pi / 4 / np.log(2) * bmin * e)
        g = np.zeros((ny, nx))
        g[:, (nx - 1) // 2] = g1
        d = self.data.copy()
        d[np.isnan(d)] = 0
        self.data = np.squeeze(convolve(to4dim(d), [[g]], mode='same'))
        self.rotate(bpa)
        self.beam[1] = self.beam[0]
        self.beam[2] = 0

    def deproject(self, pa: FloatInput = 0,
                  incl: FloatInput = 0,
                  **kwargs: Any) -> None:
        """Exapnd by a factor of 1/cos(incl) in the direction of pa+90
        deg.

        Args:
            pa (float, optional): Position angle in the unit of degree.
                Defaults to 0.
            incl (float, optional): Inclination angle in the unit of
                degree. Defaults to 0.
        """
        ci = np.cos(np.radians(incl))
        A = np.linalg.multi_dot([Mrot(pa), Mfac(1, ci), Mrot(-pa)])
        yxnew = dot2d(A, np.meshgrid(self.y, self.x, indexing='ij'))
        self.data = RGIxy(self.y, self.x, self.data, yxnew, **kwargs)
        if None not in self.beam:
            bmaj, bmin, bpa = self.beam
            a, b = np.linalg.multi_dot([Mfac(1 / bmaj, 1 / bmin),
                                        Mrot(pa - bpa),
                                        Mfac(1, ci),
                                        Mrot(-pa)]).T
            alpha = (np.dot(a, a) + np.dot(b, b)) / 2
            beta = np.dot(a, b)
            gamma = (np.dot(a, a) - np.dot(b, b)) / 2
            bpa_new = np.arctan(beta / gamma) / 2 * np.degrees(1)
            if beta * bpa_new >= 0:
                bpa_new += 90
            Det = np.sqrt(beta**2 + gamma**2)
            bmaj_new = 1 / np.sqrt(alpha - Det)
            bmin_new = 1 / np.sqrt(alpha + Det)
            self.beam = np.array([bmaj_new, bmin_new, bpa_new])

    def _fit_image(self, chan: IntegerScalar | None) -> np.ndarray:
        if self.data.ndim == 2:
            if chan is not None:
                raise ValueError('chan must be None when fitting a 2D image.')
            return self.data
        if self.data.ndim != 3:
            raise ValueError('2D fitting requires an image or a cube.')
        if (not isinstance(chan, (int, np.integer))
                or isinstance(chan, (bool, np.bool_))):
            raise ValueError('A cube requires an integer chan for 2D fitting.')
        if not -len(self.data) <= chan < len(self.data):
            raise ValueError('chan is outside the cube channel range.')
        return self.data[int(chan)]

    def _fit_pixelperbeam(self) -> FloatInput:
        if self.beam[0] is None or self.beam[1] is None:
            return 1.0
        sizes = np.asarray(self.beam[:2])
        if not np.all(np.isfinite(sizes)) or np.any(sizes <= 0):
            raise ValueError('Fitting requires finite, positive beam sizes.')
        area = np.abs(self.dx * self.dy)
        if not np.isfinite(area) or area <= 0:
            raise ValueError('Fitting requires finite, nonzero pixel sizes.')
        factor = np.pi * sizes[0] * sizes[1] / (4 * np.log(2) * area)
        print('In the fitting, sigma is multiplied by sqrt(pixel-per-beam)'
              ' to account for beam noise correlation.')
        return factor

    @_need_multipixels
    def fit2d(self,
              model: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
              bounds: np.ndarray | list[list[float]],
              progressbar: bool = False,
              kwargs_fit: dict[str, Any] | None = None,
              kwargs_plotcorner: dict[str, Any] | None = None,
              chan: IntegerScalar | None = None) -> _Fit2DResult:
        """Fit a given 2D model function to self.data.

        Requires finite, positive real scalar sigma; booleans and arrays are
        rejected. Missing beam sizes disable beam correction.
        Likelihood scalars preserve extended precision.

        Default keyword values:
            kwargs_plotcorner: ``show=False`` and ``savefig=None``.
            User-supplied values in ``kwargs_plotcorner`` override these
            defaults.

        Args:
            model (function): The model function in the form of f(par,
                x, y). It must return an ndarray matching the selected image.
            bounds (np.ndarray or list): bounds for fitting_utils.EmceeCorner.
            progressbar (bool, optional): progressbar for
                fitting_utils.EmceeCorner. Defaults to False.
            kwargs_fit (dict, optional): Arguments for
                fitting_utils.EmceeCorner.fit.
            kwargs_plotcorner (dict, optional): Arguments for
                fitting_utils.EmceeCorner.plotcorner.
            chan (int, optional): The channel number where the 2D model
                is fitted. Required for cubes; must be None for images.
                NumPy integer indices are also accepted.

        Returns:
            dict: The parameter sets (popt, plow, pmid, and phigh), the
            best 2D model array (model), and the residual from the model
            (residual).
        """
        d = self._fit_image(chan)
        if not _is_positive_real_scalar(self.sigma):
            raise ValueError('fit2d requires finite, positive scalar sigma.')
        x, y = np.meshgrid(self.x, self.y)
        if d.shape != x.shape:
            raise ValueError('Selected image shape must match the x/y grids.')
        pixelperbeam = self._fit_pixelperbeam()

        def evaluate(p: np.ndarray) -> np.ndarray:
            result = model(p, x, y)
            if not isinstance(result, np.ndarray) or result.shape != d.shape:
                raise ValueError('model must return an ndarray matching'
                                 ' the selected image shape.')
            return result

        def logl(p: np.ndarray) -> FloatInput:
            rss = np.nansum((evaluate(p) - d)**2)
            return -0.5 * rss / self.sigma**2 / pixelperbeam

        mcmc = EmceeCorner(bounds=bounds, logl=logl,
                           progressbar=progressbar)
        kwargs_fit0 = {}
        kwargs_fit0.update(kwargs_fit or {})
        mcmc.fit(**kwargs_fit0)
        kwargs_plotcorner0 = {'show': False, 'savefig': None}
        kwargs_plotcorner0.update(kwargs_plotcorner or {})
        kw_pl = kwargs_plotcorner0
        if kw_pl['show'] or kw_pl['savefig'] is not None:
            mcmc.plotcorner(**kw_pl)
        popt = mcmc.popt
        plow = mcmc.plow
        pmid = mcmc.pmid
        phigh = mcmc.phigh
        modelopt = evaluate(popt)
        residual = d - modelopt
        return {'popt': popt, 'plow': plow, 'pmid': pmid, 'phigh': phigh,
                'model': modelopt, 'residual': residual}

    def estimate_ranges(self, *, pbcor: bool = False
                        ) -> tuple[FloatScalar,
                                   FloatScalar | None,
                                   FloatScalar | None]:
        """Estimate spatial and velocity limits for the current image or cube.

        Read the data with AstroFrame first. Use the stored sigma when it
        is a finite positive scalar, or fit noise when sigma=None. Without
        PB preparation, data should have uniform noise; a supplied sigma
        assumes a zero baseline. For PB-corrected data, a supplied sigma
        describes noise before PB correction. Missing beam lengths use
        pixel-based defaults. All inputs and stored attributes are unchanged.

        Args:
            pbcor (bool, optional): Python bool; fit hist-pbcor noise and
                apply approximate PB weighting internally for PB-corrected
                data. Defaults to False.

        Returns:
            tuple: (rmax, vmin, vmax). rmax is a symmetric spatial half-width
            in the units of x/y. Velocity limits use the units of v and are
            returned in ascending order. A 2D image returns None for both
            velocity limits.
            Computed scalars are Python floats, except np.longdouble
            results retain extended precision.

        Raises:
            TypeError: pbcor is not a Python bool, or data is not a NumPy
                array.
            ValueError: Data, axes, noise, beam, or the centered finite
                region are unsuitable.
            NoiseEstimationError: Automatic histogram noise estimation failed.
        """
        v = self.v if (isinstance(self.data, np.ndarray)
                       and self.data.ndim == 3) else None
        return estimate_ranges(self.data, self.x, self.y, self.sigma,
                               v=v, beam=self.beam, pbcor=pbcor)

    def _validate_deconvolution_beam(self) -> None:
        """Reject invalid spatial beam metadata before running the fit."""
        if not self.pv:
            if (not isinstance(self.beam, (list, tuple, np.ndarray))
                    or np.shape(self.beam) != (3,)):
                raise ValueError('Deconvolution requires a three-entry beam.')
            if all(v is not None for v in self.beam):
                if (not all(_is_finite_real_scalar(v) for v in self.beam)
                        or any(v < 0 for v in self.beam[:2])):
                    raise ValueError('Deconvolution requires finite beam values'
                                     ' and nonnegative widths.')

    def _deconvolve_gaussian_fit(self, shape: np.ndarray
                                 ) -> _GaussianDeconvolutionResult:
        """Describe intrinsic shape availability without changing the fit."""
        if self.pv:
            return {'deconvolved': None,
                    'deconvolution_status': 'unsupported_pv'}
        if any(v is None for v in self.beam):
            return {'deconvolved': None,
                    'deconvolution_status': 'missing_beam'}
        try:
            intrinsic = gaussian_deconvolve(shape, self.beam)
        except ValueError:
            return {'deconvolved': None,
                    'deconvolution_status': 'unresolved'}
        return {'deconvolved': intrinsic, 'deconvolution_status': 'success'}

    @_need_multipixels
    def gaussfit2d(self, chan: IntegerScalar | None = None,
                   *, progressbar: bool = False) -> _GaussFit2DResult:
        """Fit a 2D Gaussian function to self.data using
        fitting_utils.gaussfit2d(). With sigma=None, noise is estimated
        from an initial fit. Supplied sigma must be a finite positive real
        scalar; booleans and arrays are rejected. Missing beam sizes disable
        beam correction.

        Args:
            chan (int): The channel number where the 2D Gaussian is
                fitted. Required for cubes; must be None for images.
                NumPy integer indices are also accepted.
            progressbar (bool): Display the MCMC progress bar. Defaults to False.

        Returns:
            dict: The best parameter set (popt), the error set (perr),
            the best 2D Gaussian array (model), the residual from the
            model (residual), and the coordinates of the best-fit center
            (center). The fitted spatial offsets are divided by dist before
            conversion to sky coordinates. All these observed-fit outputs
            retain their observed-fit meaning. Deconvolution is always
            attempted for spatial images and cube channels using self.beam.
            The deconvolved result is a GaussianShape tuple
            (major FWHM, minor FWHM, PA) or None; deconvolution_status is success, unresolved (no Gaussian
            solution), missing_beam (any beam entry is None), or unsupported_pv.
            Successful zero-width limiting solutions are allowed. Scalars are
            Python floats, preserving extended-precision NumPy floating
            scalars. No intrinsic uncertainties or upper limits are computed;
            perr remains the observed-fit uncertainty.

        Notes:
            The fit and self.beam must use the same length units and current
            coordinate frame. PA is measured from +y toward +x. The processed
            beam is used directly after swapxy; display flips need no angle
            correction. Invalid complete beam metadata raises ValueError.
        """
        self._validate_deconvolution_beam()
        z = self._fit_image(chan)
        if z.shape != (len(self.y), len(self.x)):
            raise ValueError('Selected image shape must match the x/y grids.')
        if self.sigma is not None and not _is_positive_real_scalar(self.sigma):
            raise ValueError('gaussfit2d requires finite, positive scalar'
                             ' sigma or None.')
        # Automatic estimation is handled by the underlying fitter; there is
        # no supplied sigma to scale in that case.
        sigma = None
        if self.sigma is not None:
            sigma = self.sigma * np.sqrt(self._fit_pixelperbeam())
            sigma = _normalize_float(sigma)
        res = gaussfit2d(xdata=self.x, ydata=self.y, zdata=z,
                         sigma=sigma, show=False, progressbar=progressbar,
                         nwalkersperdim=4)
        popt, perr = res['popt'], res['perr']
        model = gaussian2d(np.meshgrid(self.x, self.y), *popt)
        residual = z - model
        if self.center is not None:
            newcenter = xy2coord(popt[1:3] / self.dist / 3600,
                                 coordorg=self.center)
        else:
            newcenter = None
        return {'popt': popt, 'perr': perr, 'model': model,
                'residual': residual, 'center': newcenter,
                **self._deconvolve_gaussian_fit(popt[3:6])}

    def histogram(self, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
        """Output histogram of self.data using numpy.histogram. This
        method can take the arguments of numpy.histogram.

        Returns:
            tuple: (bin centers, histogram)
        """
        valid = ~np.isnan(self.data)
        if kwargs.get('weights') is not None:
            weights = np.asarray(kwargs['weights'])
            if weights.shape != self.data.shape:
                raise ValueError('weights must have the same shape as data.')
            kwargs['weights'] = weights[valid]
        hist, hbin = np.histogram(self.data[valid], **kwargs)
        hbin = (hbin[:-1] + hbin[1:]) / 2
        return hbin, hist

    def mask(self, dataformask: np.ndarray | None = None,
             includepix: list[float] | tuple[float, float] | np.ndarray = [],
             excludepix: list[float] | tuple[float, float] | np.ndarray = []
             ) -> None:
        """Mask data in place using inclusive include and strict exclude ranges.

        Include endpoints survive; exclude endpoints survive. With both ranges,
        pixels outside the include range or strictly inside the exclude range
        become NaN. A lower-dimensional mask must broadcast to the data shape;
        an equal-dimensional mask must match it. NaN mask values do not satisfy
        either removal comparison. Existing data NaNs remain NaN.

        Floating/complex arrays retain their dtypes, including extended
        precision, and are modified in place. With either range specified,
        Boolean/integer data are replaced by a floating array to represent NaN.
        Without ranges, data and dtype are unchanged. A mask that does not
        share storage with data is not modified. Shared storage follows the
        same in-place changes; no copy of floating data is made automatically.

        Args:
            dataformask (np.ndarray, optional): 2D or 3D array is used
                for specifying the mask.
            includepix (list, tuple or np.ndarray, optional): Inclusive range.
                Defaults to [].
            excludepix (list, tuple or np.ndarray, optional): Open range to mask.
                Defaults to [].
        """
        if dataformask is None:
            dataformask = self.data
        if len(includepix) not in [0, 2] or len(excludepix) not in [0, 2]:
            raise ValueError('includepix and excludepix must be empty'
                             ' or [min, max].')
        if np.ndim(self.data) > np.ndim(dataformask):
            print('The mask is broadcasted.')
            try:
                mask = np.broadcast_to(dataformask, np.shape(self.data))
            except ValueError as exc:
                raise ValueError('dataformask must be broadcastable'
                                 ' to the data shape;'
                                 f' got {np.shape(dataformask)}'
                                 f' and {np.shape(self.data)}.') from exc
        else:
            mask = dataformask
        if np.shape(self.data) != np.shape(mask):
            raise ValueError('dataformask must have the same shape as data'
                             ' after broadcasting;'
                             f' got {np.shape(dataformask)}'
                             f' and {np.shape(self.data)}.')

        if ((len(includepix) == 2 or len(excludepix) == 2)
                and self.data.dtype.kind in 'biu'):
            self.data = self.data.astype(float)
        if len(includepix) == 2:
            self.data[(mask < includepix[0]) + (includepix[1] < mask)] = np.nan
        if len(excludepix) == 2:
            self.data[(excludepix[0] < mask) * (mask < excludepix[1])] = np.nan

    def moment(self, vmask: np.ndarray | None = None,
               threshold_cube: RealScalar = 3,
               threshold_mom0: RealScalar = 3) -> None:
        """Store integrated intensity, mean velocity, and velocity dispersion.

        Uses the current data axis order (v, y, x), including after a
        swapped read. Requires a nonempty real 3D cube, a finite 1D velocity
        grid matching its first axis, finite positive scalar sigma, and
        finite nonzero scalar dv. Multiple channels must be uniformly
        spaced with spacing magnitude abs(dv) (relative tolerance 1e-5).
        NaNs in the cube are ignored; infinities are rejected.

        Args:
            vmask (np.ndarray or None, optional): 1D Boolean array with one
                entry per channel. True selects a channel. None selects all
                channels; at least one must be selected.
            threshold_cube (RealScalar, optional): Finite nonnegative noise
                multiple used to select intensities for moments 1 and 2.
                Values equal to the threshold survive. Defaults to 3.
            threshold_mom0 (RealScalar, optional): Finite nonnegative
                multiple of sigma_mom0 below which moments 1 and 2 are
                masked. Values equal to the threshold survive. Defaults to 3.
                Both thresholds accept Python/NumPy real scalars, excluding
                booleans and arrays.

        Returns:
            None: Stores mom0, mom1, and mom2 as (y, x) NumPy arrays.
            mom0 sums selected intensities times abs(dv), without cube
            thresholding. mom1 is the intensity-weighted velocity; mom2 is
            the weighted standard deviation, not FWHM. Both are NaN where
            mom0 fails its threshold or no positive weight survives.
            All-NaN spectra have mom0=0. sigma_mom0 is
            sqrt(number of selected channels) * sigma * abs(dv), assuming
            independent channel noise, even where data are NaN. It is a
            Python float, except np.longdouble retains extended precision.
            mom0 and sigma_mom0 use intensity times velocity units; mom1
            and mom2 use the units of v. Input arrays are not modified.

        Raises:
            TypeError: data, v, or a supplied vmask is not a NumPy array.
            ValueError: Shapes, numeric values, channel selection, noise,
                spacing, or thresholds do not satisfy the requirements.
        """
        vmask = _validate_moment_inputs(self.data, self.v, self.sigma, self.dv,
                                        vmask, threshold_cube, threshold_mom0)
        data = np.where(vmask[:, None, None], self.data, 0)
        dv = abs(self.dv)
        mom0 = np.nansum(data, axis=0) * dv
        sigma_mom0 = np.sqrt(np.count_nonzero(vmask)) * self.sigma * dv
        if (isinstance(self.sigma, np.longdouble)
                or isinstance(dv, np.longdouble)):
            sigma_mom0 = np.longdouble(sigma_mom0)
        sigma_mom0 = _normalize_float(sigma_mom0)
        w = np.where(data >= threshold_cube * self.sigma, data, 0)
        total = np.sum(w, axis=0)
        w = np.divide(w, total,
                      out=np.zeros_like(w, dtype=np.result_type(w, float)),
                      where=total > 0)
        mask = (mom0 < threshold_mom0 * sigma_mom0) | (total <= 0)

        def wmean(x: np.ndarray) -> np.ndarray:
            return np.where(mask, np.nan, np.nansum(w * x, axis=0))

        v = self.v[:, None, None]
        mom1 = wmean(v)
        mom2 = np.sqrt(wmean((v - mom1)**2))
        self.mom0: np.ndarray = mom0
        self.mom1: np.ndarray = mom1
        self.mom2: np.ndarray = mom2
        self.sigma_mom0: FloatScalar = sigma_mom0

    def _gfit_profile(self, prof: np.ndarray, gaussfit: bool
                      ) -> dict[str, list[np.ndarray]]:
        if not gaussfit:
            return {}

        gfitres = {}
        nprof = len(prof)
        res = [None] * nprof
        for i in range(nprof):
            res[i] = gaussfit1d(xdata=self.v, ydata=prof[i],
                                sigma=None, show=True,
                                nwalkersperdim=8)
        gfitres['best'] = [a['popt'][:3] for a in res]
        gfitres['error'] = [a['perr'][:3] for a in res]
        return gfitres

    def profile(self, coords: list[str] | tuple[str, ...] | np.ndarray = [],
                xlist: list[RealScalar] | tuple[RealScalar, ...] | np.ndarray = [],
                ylist: list[RealScalar] | tuple[RealScalar, ...] | np.ndarray = [],
                ellipse: list[RealScalar] | tuple[RealScalar, RealScalar, RealScalar]
                | list[list[RealScalar] | tuple[RealScalar, RealScalar, RealScalar]]
                | np.ndarray | None = None,
                ninterp: IntegerScalar = 1,
                flux: bool = False, gaussfit: bool = False
                ) -> tuple[np.ndarray, np.ndarray, dict[str, list[np.ndarray]]]:
        """Get a list of line profiles at given spatial coordinates.

        Args:
            coords (list, tuple, or np.ndarray, optional): Sky coordinates.
                Angular offsets are multiplied by dist to match the spatial
                grids. Defaults to [].
            xlist (list, tuple, or np.ndarray, optional): Offset from center
                in the same units as x. Defaults to [].
            ylist (list, tuple, or np.ndarray, optional): Offset from center
                in the same units as y. Defaults to [].
            ellipse (list, tuple, or np.ndarray, optional): One
                [major, minor, pa] triple shared by all positions, or one
                triple per position. None selects nearest pixels.
            ninterp (int or np.integer, optional): Positive interpolation factor.
                Booleans, floats, and arrays are rejected. Defaults to 1.
            flux (bool, optional): Sum selected pixels. With a complete beam,
                assume Jy/beam and convert to Jy using the x/y pixel sizes.
                If any beam entry is None, print a message once per call,
                assume Jy/pixel, and return the sum without beam-area
                conversion. Units are not detected automatically. With
                ninterp > 1, the sum uses interpolated pixels; no pixel-area
                correction is applied in the beam-free case. Defaults to False.
            gaussfit (bool, optional): Fit the profiles. Defaults to
                False.

        Returns:
            tuple: (v, profiles, fit results). Profiles have shape
            (number of positions, number of channels). Fit results are {}
            when disabled, or best/error lists of parameter arrays.
        """
        if np.ndim(self.data) != 3 or self.v is None:
            raise ValueError('profile() requires 3D data with v, y, and x axes.')
        if len(xlist) != len(ylist):
            raise ValueError('xlist and ylist must have the same length.')
        if len(coords) == 0 and len(xlist) == 0:
            raise ValueError('Provide coords or matching xlist and ylist values.')

        data, xf, yf = filled2d(self.data, self.x, self.y, ninterp)
        x, y = np.meshgrid(xf, yf)
        if len(coords) > 0:
            xlist, ylist = coord2xy(coords, self.center) * 3600. * self.dist
        nprof = len(xlist)
        dtype = data.dtype if data.dtype.kind in 'fc' else np.dtype(float)
        prof = np.empty((nprof, len(self.v)), dtype=dtype)
        ellipses = _profile_ellipses(ellipse, nprof)
        calc = np.sum if flux else np.mean
        for i, (xc, yc, e) in enumerate(zip(xlist, ylist, ellipses)):
            major, minor, pa = e
            z = dot2d(Mrot(-pa), [y - yc, x - xc])
            if major == 0 or minor == 0:
                r = np.hypot(*z)
                idx = np.unravel_index(np.argmin(r), np.shape(r))
                prof[i] = [d[idx] for d in data]
            else:
                r = np.hypot(*dot2d(Mfac(2 / major, 2 / minor), z))
                prof[i] = [calc(d[r <= 1]) for d in data]
        if flux and None not in self.beam:
            if None in [self.dx, self.dy]:
                raise ValueError(
                    'flux=True with a complete beam requires x/y pixel sizes.')
            else:
                Omega = np.pi * self.beam[0] * self.beam[1] / 4. / np.log(2.)
                prof *= np.abs(self.dx * self.dy) / Omega
        elif flux:
            print('profile(flux=True): Beam metadata are missing or incomplete;'
                  ' assuming Jy/pixel and summing pixels'
                  ' without beam-area conversion.')
        gfitres = self._gfit_profile(prof, gaussfit)
        return self.v, prof, gfitres

    def rotate(self, pa: FloatInput = 0, **kwargs: Any) -> None:
        """Counter clockwise rotation with respect to the center.

        Args:
            pa (float, optional): Position angle in the unit of degree.
                Defaults to 0.
        """
        yxnew = dot2d(Mrot(-pa), np.meshgrid(self.y, self.x, indexing='ij'))
        self.data = RGIxy(self.y, self.x, self.data, yxnew, **kwargs)
        if self.beam[2] is not None:
            if isinstance(self.beam, tuple):
                self.beam = list(self.beam)
            self.beam[2] = _normalize_float(self.beam[2] + pa)

    def slice(self, length: FloatInput,
              pa: FloatInput = 0,
              dx: FloatInput | None = None, **kwargs: Any
              ) -> tuple[np.ndarray, np.ndarray]:
        """Get 1D slice with given a length and a position-angle.

        Args:
            length (float or np.floating): Required finite positive slice
                length. Booleans and arrays are rejected.
            pa (float, optional): Position angle in the unit of degree.
                Defaults to 0.
            dx (float or np.floating, optional): Finite positive grid increment.
                Booleans and arrays are rejected. None uses abs(self.dx).

        Returns:
            tuple: (positions, data). Data have shape (npositions,) for
            images or (nchannels, npositions) for cubes.
        """
        if self.data.ndim not in (2, 3):
            raise ValueError('slice() requires a 2D image or 3D cube.')
        if dx is None and self.dx is not None:
            dx = np.abs(self.dx)
        if dx is None:
            raise ValueError('slice() requires dx or an x grid with pixel size.')
        _require_positive_real_scalar(dx, 'dx')
        _require_positive_real_scalar(length, 'length')

        n = int(np.ceil(length / 2 / dx))
        r = np.linspace(-n, n, 2 * n + 1) * dx
        pa_rad = np.radians(pa)
        yg, xg = r * np.cos(pa_rad), r * np.sin(pa_rad)
        z = RGIxy(self.y, self.x, self.data, (yg, xg), **kwargs)
        z = np.asarray(z).reshape(self.data.shape[:-2] + (len(r),))
        return r, z

    def todict(self) -> dict[str, Any]:
        """Output the attributes as a dictionary that can be input to
        PlotAstroData.

        Returns:
            dict: Output that can be input to PlotAstroData. Arrays and
            lists are shared references, not copies.
        """
        d = {'data': self.data, 'x': self.x, 'y': self.y, 'v': self.v,
             'fitsimage': self.fitsimage, 'beam': self.beam, 'Tb': self.Tb,
             'restfreq': self.restfreq, 'cfactor': self.cfactor,
             'sigma': self.sigma, 'center': self.center, 'pv': self.pv,
             'bunit': self.bunit}
        return d

    def _put_header(self, h: '_types.Header | dict[str, Any]', t: Literal['x', 'y', 'v'],
                    crpix: IntegerScalar, crval: RealScalar,
                    cdelt: RealScalar | None = None) -> None:
        """Write axis values in the units already selected by the caller.

        FITS numeric header cards use Python floats: conversion here is an
        explicit serialization boundary and may narrow extended precision.
        """
        axis = {'x': 1, 'y': 2, 'v': 2 if self.pv else 3}[t]
        if cdelt is None:
            cdelt = getattr(self, f'd{t}')
        if cdelt is None:
            raise ValueError(f'Cannot write the {t} axis without pixel spacing.')
        h[f'NAXIS{axis}'] = len(getattr(self, t))
        h[f'CRPIX{axis}'] = int(crpix)
        h[f'CRVAL{axis}'] = float(crval)
        h[f'CDELT{axis}'] = float(cdelt)

    def _get_cvdv_in_freq(self, ck: IntegerScalar
                          ) -> tuple[FloatScalar, FloatScalar]:
        """Convert velocity reference and spacing, preserving scalar precision."""
        if self.v is None or self.dv is None:
            raise ValueError('Writing a velocity axis requires coordinates'
                             ' and spacing.')
        cv, dv = self.v[ck], self.dv
        if (self.restfreq is not None
            and (not _is_finite_real_scalar(self.restfreq)
                 or self.restfreq < 0)):
            raise ValueError('restfreq must be finite and positive,'
                             ' or None/0.')
        if self.restfreq is None or self.restfreq == 0:
            warnings.warn('No valid restfreq.'
                          ' The velocity axis is saved as is.',
                          UserWarning)
        else:
            from plotastrodata import const_utils as cu

            cv = (1 - cv / cu.c_kms) * self.restfreq
            dv = -dv / cu.c_kms * self.restfreq
        return (_normalize_float(cv, force_float=True),
                _normalize_float(dv, force_float=True))

    def _spatial_fits_header(self, h: dict[str, Any]) -> None:
        """Add spatial WCS cards in degrees for the current axis order.

        Header values are export scalars; in-memory grids retain precision.
        """
        ci = nearest_index(self.x)
        celestial = self.center is not None and not self.pv
        if celestial:
            cj = nearest_index(self.y)
            coord = xy2coord([self.x[ci] / self.dist / 3600,
                              self.y[cj] / self.dist / 3600], self.center)
            _, frame, _ = _getframe(coord, as_frame=True)
            cx, cy = frame.ra.degree, frame.dec.degree
            h.update(CTYPE1='RA---SIN', CTYPE2='DEC--SIN',
                     CUNIT1='deg', CUNIT2='deg')
            h.pop('EQUINOX', None)
            h['RADESYS'] = frame.name.upper()
            if hasattr(frame, 'equinox'):
                h['EQUINOX'] = float(frame.equinox.jyear)
            self._put_header(h, 'x', ci + 1, cx, self.dx / self.dist / 3600)
            self._put_header(h, 'y', cj + 1, cy, self.dy / self.dist / 3600)
        else:
            h.update(CTYPE1='LINEAR', CUNIT1='deg')
            self._put_header(h, 'x', ci + 1, self.x[ci] / self.dist / 3600,
                             self.dx / self.dist / 3600)
            if not self.pv:
                cj = nearest_index(self.y)
                h.update(CTYPE2='LINEAR', CUNIT2='deg')
                self._put_header(h, 'y', cj + 1, self.y[cj] / self.dist / 3600,
                                 self.dy / self.dist / 3600)

    def _spectral_fits_header(self, h: dict[str, Any]) -> None:
        """Add frequency or velocity cards to the cube/PV spectral axis."""
        if self.v is None:
            raise ValueError('A cube or PV image requires'
                             ' velocity coordinates.')
        ck = nearest_index(self.v)
        cv, dv = self._get_cvdv_in_freq(ck)
        axis = 2 if self.pv else 3
        frequency = self.restfreq is not None and self.restfreq != 0
        h[f'CTYPE{axis}'] = 'FREQ' if frequency else 'VRAD'
        h[f'CUNIT{axis}'] = 'Hz' if frequency else 'km/s'
        self._put_header(h, 'v', ck + 1, cv, dv)

    def _build_fits_header(self) -> dict[str, Any]:
        """Rebuild processed WCS and metadata in a separate export payload.

        Numeric FITS cards may narrow extended precision to Python floats.
        PV output uses original sky-beam metadata when available.
        """
        # Retain non-coordinate metadata; rebuild WCS for processed data.
        h = dict(self.fitsheader.items()) if self.fitsheader is not None else {}
        for key in list(h):
            onenumkeys = r'^(NAXIS|CTYPE|CUNIT|CRPIX|CRVAL|CDELT|CROTA)\d*$'
            twonumkeys = r'^(PC|CD|PV|PS)\d+_\d+$'
            if (re.match(onenumkeys, key) or re.match(twonumkeys, key)
                    or key in ('WCSAXES', 'LONPOLE', 'LATPOLE')):
                del h[key]
        self._spatial_fits_header(h)
        if self.pv or self.data.ndim == 3:
            self._spectral_fits_header(h)
        beam = self.beam_org if self.pv else self.beam
        if beam is not None and None not in beam:
            h['BMAJ'] = float(beam[0] / self.dist / 3600)
            h['BMIN'] = float(beam[1] / self.dist / 3600)
            h['BPA'] = float(beam[2])
        elif self.pv and not all(k in h for k in ('BMAJ', 'BMIN', 'BPA')):
            warnings.warn('Original sky beam unavailable;'
                          ' omitting FITS beam metadata.',
                          UserWarning)
            for key in ('BMAJ', 'BMIN', 'BPA'):
                h.pop(key, None)
        if self.bunit is not None:
            h['BUNIT'] = self.bunit
        if self.restfreq is not None and self.restfreq > 0:
            h['RESTFRQ'] = float(self.restfreq)
        return h

    @_need_multipixels
    def writetofits(self, fitsimage: PathInput = 'out.fits',
                    header: '_types.Header | dict[str, Any] | None' = None) -> None:
        """Write a single image or cube, overwriting an existing file.

        Spatial axes use degrees, undoing any distance scaling applied by
        AstroFrame.read. Known sky centers use celestial coordinates;
        otherwise spatial axes are linear angular offsets. PV spatial axes
        are also angular offsets. Spectral axes use Hz
        when restfreq is known, otherwise radio velocity in km/s.

        Axis roles follow the current data order. A prior swapxy is not
        undone; PV output still treats x as position and y/v as velocity.

        header optionally overrides generated cards. Numeric FITS cards are
        serialized as Python floats, which can narrow extended precision.
        Missing required grid spacing raises ValueError.
        """
        if (not isinstance(self.data, np.ndarray)
                or self.data.ndim not in (2, 3)):
            raise ValueError('writetofits requires a single 2D image'
                             ' or 3D cube.')
        _require_positive_real_scalar(self.dist, 'dist')
        h = self._build_fits_header()
        h.update(header or {})
        from plotastrodata.fits_utils import data2fits

        data2fits(d=self.data, h=h, fitsimage=str(fitsimage))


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


ASTRODATA_ARGS = ['fitsimage', 'data', 'Tb', 'sigma', 'center', 'restfreq',
                  'cfactor', 'bunit', 'fitsimage_org', 'sigma_org',
                  'beam_org', 'fitsheader', 'pv', 'pvpa']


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


@pydantic_dataclass(config=ConfigDict(arbitrary_types_allowed=True))
class AstroFrame():
    """Parameter set to limit and reshape the data in the AstroData
    format. Ordinary numeric inputs become Python floats; extended-precision
    NumPy floating scalars retain their precision.

    Args:
        vmin (float, optional): Velocity at the upper left. Defaults to
            -1e20.
        vmax (float, optional): Velocity at the lower bottom. Defaults
            to 1e20.
        vsys (float, optional): Each channel shows v-vsys. Defaults to
            0..
        center (str, optional): Central coordinate like '12h34m56.7s
            12d34m56.7s'. Defaults to None.
        fitsimage (str or os.PathLike, optional): FITS file for the center
            and ``read_grid()``. Defaults to None.
        rmax (float, optional): The x range is [-rmax, rmax]. The y
            range is [-rmax, rmax]. Defaults to 1e10.
        xmax (float, optional): The x range is [xmin, xmax]. Defaults to
            None.
        xmin (float, optional): The x range is [xmin, xmax]. Defaults to
            None.
        ymax (float, optional): The y range is [ymin, ymax]. Defaults to
            None.
        ymin (float, optional): The y range is [ymin, ymax]. Defaults to
            None.
        dist (float, optional): Change x and y in arcsec to au. Defaults
            to 1..
        xoff (float, optional): Map center relative to the center.
            Defaults to 0.
        yoff (float, optional): Map center relative to the center.
            Defaults to 0.
        xflip (bool, optional): True means left is positive x. Defaults
            to True.
        yflip (bool, optional): True means bottom is positive y.
            Defaults to False.
        swapxy (bool, optional): True means x and y are swapped.
            Defaults to False.
        pv (bool, optional): Mode for PV diagram. Defaults to False.
        quadrants (str, optional): '13' or '24'. Quadrants to take mean.
            None means not taking mean. Defaults to None.
    """
    rmax: ValidatedFloat = 1e10
    xmax: ValidatedFloat | None = None
    xmin: ValidatedFloat | None = None
    ymax: ValidatedFloat | None = None
    ymin: ValidatedFloat | None = None
    dist: ValidatedFloat = 1.0
    center: str | None = None
    fitsimage: PathInput | None = None
    xoff: ValidatedFloat = 0.0
    yoff: ValidatedFloat = 0.0
    vsys: ValidatedFloat = 0.0
    vmin: ValidatedFloat = -1e20
    vmax: ValidatedFloat = 1e20
    xflip: bool = True
    yflip: bool = False
    swapxy: bool = False
    pv: bool = False
    quadrants: Literal['13', '24'] | None = None

    xskip: int = field(init=False, default=1, repr=False, compare=False)
    yskip: int = field(init=False, default=1, repr=False, compare=False)
    xdir: int = field(init=False, repr=False, compare=False)
    ydir: int = field(init=False, repr=False, compare=False)
    xlim: list[ValidatedFloat] = field(init=False, repr=False, compare=False)
    ylim: list[ValidatedFloat] = field(init=False, repr=False, compare=False)
    vlim: list[ValidatedFloat] = field(init=False, repr=False, compare=False)
    Xlim: list[ValidatedFloat] = field(init=False, repr=False, compare=False)
    Ylim: list[ValidatedFloat] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.xdir = -1 if self.xflip else 1
        self.ydir = -1 if self.yflip else 1
        self.xmin = -self.rmax if self.xmin is None else self.xmin
        self.xmax = self.rmax if self.xmax is None else self.xmax
        self.ymin = -self.rmax if self.ymin is None else self.ymin
        self.ymax = self.rmax if self.ymax is None else self.ymax
        if self.xflip:
            self.xmin, self.xmax = self.xmax, self.xmin
        if self.yflip:
            self.ymin, self.ymax = self.ymax, self.ymin
        xlim = [self.xoff + self.xmin, self.xoff + self.xmax]
        ylim = [self.yoff + self.ymin, self.yoff + self.ymax]
        vlim = [self.vmin, self.vmax]
        if self.pv:
            xlim = sorted(xlim)
            if not self.xflip:
                xlim.reverse()
        self.xlim, self.ylim, self.vlim = xlim, ylim, vlim
        _x, _y = (xlim, vlim) if self.pv else (xlim, ylim)
        self.Xlim, self.Ylim = (_y, _x) if self.swapxy else (_x, _y)
        if self.quadrants is not None:
            self.Xlim = [0, self.rmax]
            self.Ylim = [0, min(self.vmax, -self.vmin)]
        if self.fitsimage is not None and self.center is None:
            from plotastrodata.fits_utils import FitsData

            with FitsData(self.fitsimage) as fd:
                self.center = fd.get_center()

    def pos2xy(self, poslist: Position | list[Position]
               | tuple[Position, ...]) -> np.ndarray:
        """Convert sky coordinates or relative numeric pairs to coordinates.

        Args:
            poslist: One sky-coordinate string or numeric pair, or a list,
                tuple, or array of positions. Mixed strings and pairs are
                supported. Zero-dimensional arrays are rejected, including
                zero-dimensional string arrays. Sky-coordinate strings require
                a center; their angular offsets are multiplied by dist and
                exchanged when swapxy=True. xflip and yflip affect only
                the display, without changing these sky offsets.
                Numeric pairs are fractions of the displayed axis limits
                and are not exchanged by swapxy.

        Returns:
            np.ndarray: Coordinates with shape (2, N), including (2, 1)
            for one position and (2, 0) for an empty collection.

        Raises:
            ValueError: If a numeric position is not a pair of real scalars,
                or sky coordinates are supplied without a center.
        """
        poslist = _prepare_positions(poslist)
        if self.center is None and any(isinstance(p, str) for p in poslist):
            clsname = type(self).__name__
            raise ValueError(f'{clsname}.pos2xy() requires "center"'
                             ' when poslist contains sky-coordinate strings.'
                             ' Set "center" explicitly or "fitsimage"'
                             ' from which the center can be determined.')
        x, y = [None] * len(poslist), [None] * len(poslist)
        for i, p in enumerate(poslist):
            if isinstance(p, str):
                x[i], y[i] = coord2xy(p, self.center) * 3600. * self.dist
                if self.swapxy:
                    x[i], y[i] = y[i], x[i]
            else:
                x[i], y[i] = rel2abs(*p, self.Xlim, self.Ylim)
        return np.array([x, y])

    def _get_restfreq(self, header: '_types.Header | dict[str, Any]'
                      ) -> FloatScalar | None:
        """Extract rest frequency from FITS header."""
        if 'RESTFRQ' in header:
            return _normalize_float(header['RESTFRQ'])
        if 'RESTFREQ' in header:
            return _normalize_float(header['RESTFREQ'])
        if 'NAXIS3' in header and header['NAXIS3'] == 1 and not self.pv:
            return _normalize_float(header['CRVAL3'])
        return None

    def _read_fitsimage(self, d: AstroData, i: int, grid: _Grid) -> _Grid:
        """Read FITS-derived values into d and return the FITS grid."""
        if d.fitsimage[i] is None:
            return grid

        from plotastrodata.fits_utils import FitsData

        with FitsData(d.fitsimage[i]) as fd:
            if d.fitsheader[i] is None:
                d.fitsheader[i] = fd.get_header()
            if d.center[i] is None and not self.pv:
                d.center[i] = fd.get_center()
            if d.restfreq[i] is None:
                d.restfreq[i] = self._get_restfreq(d.fitsheader[i])
            d.data[i] = fd.get_data()
            grid = fd.get_grid(center=d.center[i], dist=self.dist,
                               restfreq=d.restfreq[i], vsys=self.vsys,
                               pv=self.pv)
            if fd.wcsrot:
                d.center[i] = fd.get_center()
            d.beam[i] = fd.get_beam(dist=self.dist)
            d.bunit[i] = fd.get_header('BUNIT')
        return list(grid)

    def _shift_center(self, grid: _Grid, corg: str | None) -> str | None:
        """Shift the spatial grids in place and return their new center."""
        cnew = self.center
        if self.pv or cnew is None or corg is None or corg == cnew:
            return corg

        cx, cy = coord2xy(corg, cnew) * 3600 * self.dist
        grid[0] = grid[0] + cx  # Don't use += cx.
        grid[1] = grid[1] + cy  # Don't use += cy.
        return cnew

    def _validate_data_grid(self, shape: tuple[int, ...], grid: _Grid,
                            dataset: int) -> None:
        """Validate the squeezed array shape before trimming or subsampling."""
        shape = tuple(n for n in shape if n != 1)
        if len(shape) not in [2, 3]:
            raise ValueError(
                f'Dataset {dataset} must be 2D or 3D; got shape {shape}.')

        x, y, v = grid
        required = [('x', x, shape[-1])]
        if self.pv:
            required.append(('v', v, shape[-2]))
        else:
            required.append(('y', y, shape[-2]))
            if len(shape) == 3:
                required.append(('v', v, shape[-3]))
        for name, axis, expected in required:
            if axis is None:
                raise ValueError(
                    f'Dataset {dataset} requires a {name} coordinate array.')
            if np.ndim(axis) != 1:
                raise ValueError(
                    f'Dataset {dataset} {name} must be a 1D array.')
            if len(axis) != expected:
                raise ValueError(
                    f'Dataset {dataset} {name} has length {len(axis)}, but '
                    f'the corresponding data axis has length {expected}.')

    def _process_grid(self, grid: _Grid, data: np.ndarray | None = None
                      ) -> tuple[np.ndarray | None, np.ndarray, np.ndarray,
                                 np.ndarray | None]:
        """Apply the same axis operations with or without image pixels."""
        data, (x, y, v) = trim(data=data, x=grid[0], y=grid[1], v=grid[2],
                               xlim=self.xlim, ylim=self.ylim,
                               vlim=self.vlim, pv=self.pv)
        if v is not None and len(v) > 1 and v[1] < v[0]:
            v = v[::-1]
            if data is not None:
                data = data[::-1]
            print('Velocity has been inverted.')
        if self.pv:
            y = v
        if self.swapxy:
            x, y = y, x
            if data is not None:
                data = np.swapaxes(data, -2, -1)
        x, y = x[::self.xskip], y[::self.yskip]
        if data is not None:
            data = data[..., ::self.yskip, ::self.xskip]
        return data, x, y, y if self.pv else v

    def read_grid(self, restfreq: FloatInput | None = None,
                  xskip: IntegerScalar = 1, yskip: IntegerScalar = 1
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Read the processed coordinate axes from the frame's FITS header.

        Apply the same center, distance, velocity limits, axis order and
        spatial sampling as ``read()``. No pixels or beam tables are read.
        Only the header shape is checked, so pixel errors can surface later.

        Args:
            restfreq (float, optional): Rest frequency in Hz. By default use
                the FITS metadata. Zero keeps frequency coordinates in Hz.
            xskip, yskip (int or np.integer): Positive sampling steps along
                processed x and y. Both default to 1.

        Returns:
            tuple: One-dimensional (x, y, v) arrays. v is None when the FITS
            image has no spectral axis. In PV mode v follows processed y
            before quadrant averaging, including positions after swapping.

        Raises:
            ValueError: The frame has no fitsimage or the grid is invalid.
        """
        if self.fitsimage is None:
            raise ValueError('read_grid() requires a frame with fitsimage.')
        self._set_skips(xskip, yskip)
        from plotastrodata.fits_utils import FitsData

        with FitsData(self.fitsimage) as fd:
            header = fd.get_header()
            shape = tuple(header[f'NAXIS{i}']
                          for i in range(header['NAXIS'], 0, -1))
            if not shape:
                raise ValueError(f'Primary HDU in {self.fitsimage!s}'
                                 ' contains no data.')
            if restfreq is None:
                restfreq = self._get_restfreq(header)
            center = self.center
            if center is None and not self.pv:
                center = fd.get_center()
            grid = list(fd._grid_coordinates(center, self.dist, restfreq,
                                             self.vsys, self.pv))
            self._validate_data_grid(shape, grid, 0)
            self._shift_center(grid, fd.get_center() if fd.wcsrot else center)
        _, x, y, v = self._process_grid(grid)
        if self.quadrants is not None:
            if sum(n != 1 for n in shape) != 2:
                raise ValueError('data must be a 2D array.')
            x, ix = _quadrant_axis(x)
            y, iy = _quadrant_axis(y)
            x, y = x[ix:], y[iy:]
        if self.swapxy:
            print('x and y axes have been swapped; subsequent operations'
                  ' use the current axis order.')
        return x, y, v

    def _set_skips(self, xskip: IntegerScalar, yskip: IntegerScalar) -> None:
        _require_integer(xskip, 'xskip')
        _require_integer(yskip, 'yskip')
        self.xskip = int(xskip)
        self.yskip = int(yskip)

    def _trim_skip(self, d: AstroData, i: int, grid: _Grid) -> None:
        d.data[i], d.x, d.y, d.v = self._process_grid(grid, d.data[i])
        for axis in ['x', 'y', 'v']:
            setattr(d, f'd{axis}', _get_gridsep(getattr(d, axis)))

    def _convert_to_Tb(self, d: AstroData, i: int) -> None:
        """Convert Jy/beam data to brightness temperature if requested.

        Undo distance scaling for both beam sizes and fallback pixel sizes.
        """
        if not d.Tb[i]:
            return

        from plotastrodata.fits_utils import Jy2K

        header = {'RESTFREQ': d.restfreq[i]}
        if d.beam[i][0] is not None and d.beam[i][1] is not None:
            header['BMAJ'] = d.beam[i][0] / 3600 / self.dist
            header['BMIN'] = d.beam[i][1] / 3600 / self.dist
        else:
            dx = d.dy if self.swapxy else d.dx
            if dx is None:
                raise ValueError('Brightness-temperature conversion requires'
                                 ' beam sizes or at least two spatial pixels'
                                 ' to determine pixel size.')
            header.update(CDELT1=dx / self.dist / 3600, CUNIT1='deg')
        factor = Jy2K(header=header)
        d.data[i] = d.data[i] * factor
        if d.sigma[i] is not None:
            d.sigma[i] = _normalize_float(d.sigma[i] * factor)

    def _set_pv_beam(self, d: AstroData, i: int) -> None:
        """Set effective PV beam, saving an independent sky-beam array."""
        if not self.pv or d.pv[i] or None in d.beam[i]:
            return

        # An array remains one dataset's beam when read() wraps metadata again.
        bmaj, bmin, bpa = d.beam_org[i] = np.array(d.beam[i], copy=True)
        if d.pvpa[i] is None:
            d.pvpa[i] = _normalize_float(bpa)
            print('pvpa is not specified. pvpa=bpa is assumed.')
        angle = np.radians(bpa - d.pvpa[i])
        beam_incut = 1 / np.hypot(np.cos(angle) / bmaj, np.sin(angle) / bmin)
        # v/dv follow processed y by convention; the actual velocity axis
        # is horizontal after swapxy. Use its spacing for the plotted beam.
        velocity_spacing = d.dx if self.swapxy else d.dv
        d.beam[i] = np.array([np.abs(velocity_spacing), beam_incut, 0])

    def _read_one(self, d: AstroData, i: int, grid: _Grid) -> None:
        if d.center[i] == 'common':
            d.center[i] = self.center
        d.sigma_org[i] = d.sigma[i]
        grid = self._read_fitsimage(d, i, grid=grid)
        if d.data[i] is not None:
            self._validate_data_grid(np.shape(d.data[i]), grid, i)
            d.sigma[i] = estimate_rms(d.data[i], d.sigma[i])
            d.center[i] = self._shift_center(grid, d.center[i])
            self._trim_skip(d, i, grid)
            if self.quadrants is not None:
                d.data[i], d.x, d.y \
                    = quadrantmean(d.data[i], d.x, d.y, self.quadrants)
            d.data[i] = d.data[i] * d.cfactor[i]
            if d.sigma[i] is not None:
                d.sigma[i] = _normalize_float(d.sigma[i] * d.cfactor[i])
            self._convert_to_Tb(d, i)
            self._set_pv_beam(d, i)
            if self.swapxy and d.beam[i][2] is not None:
                beam = (d.beam[i].copy() if isinstance(d.beam[i], np.ndarray)
                        else list(d.beam[i]))
                angle = 90 - beam[2]
                beam[2] = _normalize_float(angle, force_float=True)
                d.beam[i] = beam
            d.pv[i] = self.pv
        d.Tb[i] = False
        d.cfactor[i] = 1
        d.fitsimage_org[i] = d.fitsimage[i]
        d.fitsimage[i] = None

    def read(self, d: AstroData, xskip: IntegerScalar = 1,
             yskip: IntegerScalar = 1) -> None:
        """Get data, grid, sigma, beam, and bunit from AstroData, which
        is a part of the input of add_color, add_contour, add_segment,
        and add_rgb.

        This method modifies ``d`` in place. During the read, the input
        fields are normalized to per-dataset lists, FITS-derived values
        are filled, trimming and coordinate-frame changes are applied,
        and bookkeeping fields such as ``fitsimage``, ``fitsimage_org``,
        ``Tb``, ``cfactor``, ``sigma``, and ``dist`` are updated.
        Multiple datasets must have matching processed coordinate grids
        (rtol=1e-7, atol=0). A mismatch raises ValueError;
        this operation mutates d in place.

        swapxy exchanges the data's last two axes and x/y coordinates, and
        changes beam angles to 90 - bpa. AstroData does not remember or undo
        this transformation: subsequent analysis and FITS writing use their
        usual axis assumptions on the current data. For PV data, v/dv follow
        processed y, which contains spatial positions after swapping.
        Original sky-beam metadata in beam_org remains unchanged.

        Args:
            d (AstroData): Dataclass for the add_* input.
            xskip, yskip (int or np.integer): Positive spatial pixel skips.
                Booleans, floats, and arrays are rejected. Defaults to 1.
        """
        self._set_skips(xskip, yskip)
        d.dist = self.dist
        for name in ASTRODATA_ARGS:
            setattr(d, name, _as_list(getattr(d, name), d.n))
        d.beam = _as_list(d.beam, d.n, isbeam=True)
        for name in ASTRODATA_ARGS + ['beam']:
            value = getattr(d, name)
            if len(value) != d.n:
                raise ValueError(
                    f'{name} must contain one value or {d.n} values; '
                    f'got {len(value)}.')
        grid = [d.x, d.y, d.v]
        shared_grid = None
        for i in range(d.n):
            self._read_one(d, i, grid.copy())
            if d.data[i] is None:
                continue
            current = [d.x, d.y, d.v]
            if shared_grid is None:
                shared_grid = [None if a is None else a.copy() for a in current]
            else:
                _validate_shared_grid(shared_grid, current, i)
        for name in ASTRODATA_ARGS + ['beam']:
            setattr(d, name, _scalar_if_single(getattr(d, name), d.n))
        if self.swapxy:
            print('x and y axes have been swapped; subsequent AstroData'
                  ' operations use the current axis order.')
