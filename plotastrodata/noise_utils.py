import numbers
import warnings
from collections.abc import Callable
from statistics import NormalDist
from typing import Any

import numpy as np

from plotastrodata._lazy_exports import lazy_exports as _lazy_exports
from plotastrodata._type_utils import (
    BeamInput,
    FloatInput,
    FloatScalar,
    IntegerScalar,
    RealScalar,
    _normalize_float,
)
from plotastrodata._validation_utils import (
    _is_uniform_spacing,
    _require_integer,
    _require_positive_real_scalar,
)
from plotastrodata.other_utils import (
    _estimate_ranges,
    _get_minarea_margin,
    _get_valid_radius,
    _validate_range_inputs,
    close_figure,
)

__getattr__ = _lazy_exports(
    __name__,
    fitting_utils=('EmceeCorner',),
)


class NoiseEstimationError(ValueError):
    """Automatic histogram noise estimation failed during range selection."""


def _uniform_bin_width(edges: np.ndarray) -> FloatScalar:
    """Validate increasing edges using their mean width (rtol=1e-5, atol=0).

    Report malformed edges, invalid intervals, and unequal widths separately.
    Finite edges alone do not guarantee finite subtraction results.
    """
    if (edges.ndim != 1 or len(edges) < 2
            or not np.all(np.isfinite(edges))):
        raise ValueError('Histogram edges must be a 1D array'
                         ' with at least two finite values.')
    widths = np.diff(edges)
    if not np.all(np.isfinite(widths)) or np.any(widths <= 0):
        raise ValueError('Histogram bin widths must be finite and positive;'
                         ' edges must be strictly increasing.')
    width = np.mean(widths)
    if not _is_uniform_spacing(widths, width):
        raise ValueError('Only equal-width bins are supported;'
                         ' use an integer bin count, bins="auto",'
                         ' or equally spaced edges'
                         ' (for example np.linspace).')
    return _normalize_float(width)


def normalize(range: tuple[float, float] = (-3.5, 3.5),
              bins: IntegerScalar = 100, *,
              edges: np.ndarray | list[float] | None = None) -> Callable:
    """Decorator factory to normalize a function over the given range.

    bins must be a positive Python/NumPy integer; booleans are rejected.
    Explicit edges override range and bins (so bins is not validated then).
    Midpoint densities are normalized using a single shared bin width.
    Edges must be equally spaced within relative tolerance 1e-5 (zero
    absolute tolerance) to accommodate rounding of float32 histogram edges.
    If all midpoint values underflow to zero, mass is placed in the bin
    containing args[1] (the model mean); a mean outside the edges produces zeros.

    Ordinary scalar outputs are Python floats. Extended-precision scalars
    and arrays, including zero-dimensional arrays, are preserved.
    """
    if edges is None:
        _require_integer(bins, 'bins')
        edges = np.linspace(*range, bins + 1)
    else:
        edges = np.array(edges, copy=True)
    width = _uniform_bin_width(edges)
    h = (edges[:-1] + edges[1:]) / 2

    def decorator(f: Callable) -> Callable:
        def wrapper(x: FloatInput | np.ndarray, *args: Any
                    ) -> FloatScalar | np.ndarray:
            array_output = isinstance(x, np.ndarray)
            area = np.sum(f(h, *args)) * width
            if area == 0:
                # The model's second parameter is its mean. Match histogram
                # edge conventions, including the closed final bin.
                mean = args[1]
                i = min(int(np.searchsorted(edges, mean, side='right')) - 1,
                        len(edges) - 2)
                if i < 0 or mean > edges[-1]:
                    return _normalize_float(np.zeros_like(x), force_float=True,
                                            array_output=array_output)
                xarr = np.asarray(x)
                inside = ((xarr >= edges[i])
                          & ((xarr <= edges[i + 1]) if i == len(edges) - 2
                             else (xarr < edges[i + 1])))
                p = np.where(inside, 1 / width, 0)
            else:
                p = f(x, *args) / area
            return _normalize_float(p, force_float=True,
                                    array_output=array_output)

        return wrapper
    return decorator


def gauss(x: FloatInput | np.ndarray,
          s: FloatInput, m: FloatInput
          ) -> FloatScalar | np.ndarray:
    """Probability density of Gaussian noise.

    Args:
        x (float or np.floating or np.ndarray): Intensity.
            The variable of the probability density.
        s (float): Standard deviation of the Gaussian noise.
        m (float): Mean of the Gaussian noise.

    Returns:
        float or np.longdouble or np.ndarray: Probability density.
        Ordinary scalar results are Python floats; extended-precision
        scalars retain their types. Array inputs, including zero-dimensional
        arrays, produce arrays with the computed dtype.
    """
    x1 = (x - m) / np.sqrt(2) / s
    p = np.exp(-x1**2)
    p = p / (np.sqrt(2 * np.pi) * s)
    return _normalize_float(p, force_float=True,
                            array_output=isinstance(x, np.ndarray))


def gauss_pbcor(x: FloatInput | np.ndarray,
                s: FloatInput, m: FloatInput,
                R: FloatInput
                ) -> FloatScalar | np.ndarray:
    """Probability density of Gaussian noise after primary-beam
    correction.

    Args:
        x (float or np.floating or np.ndarray): Intensity.
            The variable of the probability density.
        s (float): Standard deviation of the Gaussian noise.
        m (float): Mean of the Gaussian noise.
        R (float): Dimensionless outer radius r_out / r_p, where r_p is
            the primary-beam half-width at half maximum (HWHM). The
            primary-beam response at radius r is 2**(-(r / r_p)**2).

    Returns:
        float or np.longdouble or np.ndarray: Probability density.
        Ordinary scalar results are Python floats; extended-precision
        scalars retain their types. Array inputs, including zero-dimensional
        arrays, produce arrays with the computed dtype. The analytic x=0
        limit follows the same scalar/array output rule.
    """
    from scipy.special import erf

    x1 = (x - m) / np.sqrt(2) / s
    x0 = (x * 2**(-R**2) - m) / np.sqrt(2) / s
    p = erf(x1) - erf(x0)
    # Odd bin counts may have a center at zero. Use the analytic limit.
    with np.errstate(divide='ignore', invalid='ignore'):
        p = p / (2 * np.log(2) * x * R**2)
    limit = (np.exp(-m**2 / (2 * s**2)) * (1 - 2**(-R**2))
             / (np.sqrt(2 * np.pi) * s * np.log(2) * R**2))
    if np.ndim(p) == 0:
        p = limit if x == 0 else p
    else:
        p = np.where(np.asarray(x) == 0, limit, p)
    return _normalize_float(p, force_float=True,
                            array_output=isinstance(x, np.ndarray))


def select_noise(data: np.ndarray, sigma: str) -> np.ndarray:
    """Select data pixels to be used for noise estimation.

    Args:
        data (np.ndarray): Original data array.
        sigma (str): Selection methods. Multiple options are possible.
            'edge', 'out', 'neg', or 'iter'.

    Returns:
        np.ndarray: 1D array that includes only the selected pixels.
    """
    n = np.array(data, copy=True)
    if 'edge' in sigma:
        if np.ndim(n) <= 2:
            print('\'edge\' is ignored because ndim <= 2.')
        else:
            n = n[::len(n) - 1]
    if 'out' in sigma and 'pbcor' in sigma:
        print('\'out\' is ignored because of \'pbcor\'.')
    elif 'out' in sigma:
        nx = np.shape(n)[-1]
        ny = np.shape(n)[-2]
        ntmp = np.moveaxis(n, [-2, -1], [0, 1])
        ntmp[ny // 5: ny * 4 // 5, nx // 5: nx * 4 // 5] = np.nan
        if np.all(np.isnan(ntmp)):
            print('\'out\' is ignored because'
                  ' the outer region is filled with nan.')
        else:
            n = ntmp
    n = n[~np.isnan(n)]
    if 'neg' in sigma:
        n = n[n < 0]
        n = np.r_[n, -n]
    if 'iter' in sigma:
        for _ in range(5):
            n = n[np.abs(n - np.mean(n)) < 3.5 * np.std(n)]
    return n.ravel()


# The central 50% of a Gaussian leaves 25% in each tail, so its upper
# boundary is at the 75th percentile.
_GAUSSIAN_MEDIAN_SQUARE = NormalDist().inv_cdf(0.75)**2


def _median_scale(data: np.ndarray, center: FloatScalar = 0.0) -> FloatInput:
    """Evaluate sqrt(median((data - center)**2) / C) without squaring."""
    deviations = np.abs(np.subtract(data, center,
                                    dtype=np.result_type(data, np.float64)))
    lo, hi = (data.size - 1) // 2, data.size // 2
    deviations.partition((lo, hi))
    if lo == hi:
        return deviations[hi] / np.sqrt(_GAUSSIAN_MEDIAN_SQUARE)
    # Average the middle squares, avoiding overflow and underflow.
    return (np.hypot(deviations[lo], deviations[hi])
            / np.sqrt(2 * _GAUSSIAN_MEDIAN_SQUARE))


class Noise:
    """This class holds the data selected as noise, histogram, and
    best-fit function.

    The following methods are acceptable for data selection. Multiple
    options are possible.
    'edge': use data[0] and data[-1].
    'out': exclude inner 60% about axes=-2 and -1.
    'neg': use only negative values.
    'iter': exclude outliers.
    The following methods are acceptable for noise estimation. Only
    single option is possible.
    'med': estimate the standard deviation assuming zero-centered Gaussian noise.
    'hist': fit histogram with Gaussian.
    'hist-pbcor': fit histogram with PB-corrected Gaussian.
    '(no string)': calculate the mean and standard deviation.

    Always stores the selected-data mean and standard deviation as m0
    and s0, and the median and Gaussian-scaled dispersion as med and smed.
    The robust scale is ``smed = sqrt(median((data - med)**2) / C)``,
    where ``C = ndtri(0.75)**2`` is the median of a squared standard
    normal variable. For even samples, the two middle squared deviations
    are averaged before taking the square root. Histogram methods use
    med and smed for scaling. The fit determines mean and std.
    Ordinary scalar statistics are Python floats; extended-precision
    NumPy floating scalars are preserved.

    Args:
        data (np.ndarray): Original data array.
        sigma (str): Methods above, like 'edge,neg,hist-pbcor'.
    """
    def __init__(self, data: np.ndarray, sigma: str) -> None:
        self.data = select_noise(data, sigma)
        if self.data.size < 2:
            raise ValueError('Noise estimation requires at least'
                             ' two selected finite pixels.')
        self.sigma = sigma
        values = self.data.astype(np.result_type(self.data, np.float64),
                                  copy=False)
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            mean, std = np.mean(values), np.std(values)
            median = np.median(values)
            # Retry when the sum or squared deviations exceed dtype limits.
            if not np.isfinite(std) or std == 0 or not np.isfinite(median):
                scale = np.max(np.abs(values))
                if 0 < scale < np.inf:
                    scaled = values / scale
                    mean = np.mean(scaled) * scale
                    std = np.std(scaled) * scale
                    if not np.isfinite(median):
                        median = np.median(scaled) * scale
        self.m0 = _normalize_float(mean)
        self.s0 = _normalize_float(std)
        self.med = _normalize_float(median)
        self.smed = _normalize_float(_median_scale(values, self.med))
        if not np.isfinite(self.s0):
            raise ValueError('Noise estimation requires selected pixels'
                             ' with finite values.')

    def gen_histogram(self, **kwargs: Any) -> None:
        """Generate a pair of histogram and bins using numpy.histogram.

        The histogram uses (data - self.med) / self.smed, where med is
        the selected-data median and smed is the Gaussian-scaled dispersion
        computed from median squared deviations.
        A zero smed raises ValueError, including for quantized or mostly
        constant data. m0 and s0 remain the ordinary mean and std.
        Ordinary scalar statistics use Python floats;
        extended-precision scalar statistics are preserved.
        The stored range endpoints are also Python floats, except for
        extended-precision endpoints. The edges array keeps its dtype.

        Default keyword values:
            numpy.histogram: ``bins=100``, ``range=(-3.5, 3.5)``, and
            ``density=True``. User-supplied keyword arguments override
            these values. Weighted histograms are unsupported. Actual
            edges, a shared bin width, and unweighted counts are retained for fitting.
            density=False plots counts instead of densities. Uneven edges
            raise ValueError; equal widths are checked with rtol=1e-5, atol=0.
        """
        if self.smed == 0:
            raise ValueError('Histogram noise estimation requires'
                             ' selected pixels with nonzero smed.')
        _kw = {'bins': 100, 'range': (-3.5, 3.5), 'density': True}
        _kw.update(kwargs)
        if _kw.get('weights') is not None:
            raise ValueError('Noise histograms currently support'
                             ' unweighted data only.')
        n = (self.data - self.med) / self.smed
        hist, edges = np.histogram(n, **_kw)
        width = _uniform_bin_width(edges)
        counts, _ = np.histogram(n, bins=edges)
        if np.sum(counts) == 0:
            raise ValueError('Histogram range contains no selected data.')
        self.bins = len(edges) - 1
        self.range = (_normalize_float(edges[0], force_float=True),
                      _normalize_float(edges[-1], force_float=True))
        self.edges = edges
        self.bin_width = width
        self.counts = counts
        self.density = bool(_kw['density'])
        self.hist = hist
        self.hbin = (edges[:-1] + edges[1:]) / 2
        # A regenerated histogram invalidates its previous fit.
        for name in ('model', 'popt', 'mean', 'std'):
            if hasattr(self, name):
                delattr(self, name)

    def fit_histogram(self, **kwargs: Any) -> None:
        """Fit the noise histogram with
        plotastrodata.fitting_utils.EmceeCorner.

        Supports unweighted histograms with integer bin counts, automatic
        selectors, or explicit equally spaced edges. The likelihood uses raw counts
        and midpoint densities integrated with a shared bin width.
        mean and std are Python floats except for extended-precision results.
        Warns when the fitted width is within 1% of its lower bound;
        emission or outliers may have inflated the initialization scale.

        Default keyword values:
            EmceeCorner.fit: ``nwalkersperdim=4``, ``nsteps=200``, and
            ``nburnin=0``. User-supplied keyword arguments override
            these values.
        """
        from plotastrodata.fitting_utils import EmceeCorner

        _kw = {'nwalkersperdim': 4, 'nsteps': 200, 'nburnin': 0}
        _kw.update(kwargs)
        if not hasattr(self, 'hist'):
            self.gen_histogram()
            print('Noise.gen_histogram() was done with default arguments.')
        f = gauss_pbcor if 'pbcor' in self.sigma else gauss
        model = normalize(edges=self.edges)(f)
        bounds = [[0.1, 2], [-2, 2]]
        if 'pbcor' in self.sigma:
            bounds.append([0.1, 2])
        # curve_fit does not work for this fitting.
        # For binned data, sigma^2 is the expected number of data in each bin.

        def logl(p: np.ndarray) -> FloatInput:
            numobs = self.counts
            numexp = model(self.hbin, *p) * self.bin_width * np.sum(numobs)
            chi2 = np.sum((numobs - numexp)**2 / numexp.clip(1, None))
            return -0.5 * chi2

        fitter = EmceeCorner(bounds=bounds, logl=logl)
        fitter.fit(**_kw)
        self.popt = fitter.popt
        if self.popt[0] <= bounds[0][0] * 1.01:
            warnings.warn(
                "Histogram fit is near the minimum width; noise may be"
                " overestimated. Try sigma='iter,hist', 'neg,hist',"
                " or 'out,hist'.",
                UserWarning, stacklevel=2,
            )
        self.mean = _normalize_float(self.popt[1] * self.smed + self.med)
        self.std = _normalize_float(self.popt[0] * self.smed)
        self.model = model(self.hbin, *self.popt)
        if not self.density:
            self.model = self.model * self.bin_width * np.sum(self.counts)

    def plot_histogram(self, savefig: dict | str | None = None,
                       show: bool = False) -> None:
        """Make a simple figure of the histogram and model.

        Args:
            savefig (dict or str, optional): Passed to ``close_figure``.
                Existing files may be overwritten, and the figure is
                closed after saving/showing. Defaults to None.
            show (bool, optional): True means doing plt.show(). Defaults
                to False.
        """
        import matplotlib.pyplot as plt

        if not hasattr(self, 'model'):
            self.fit_histogram()
            print('Noise.fit_histogram() was done with default arguments.')
        fig, ax = plt.subplots()
        ax.plot(self.hbin, self.hist, drawstyle='steps-mid')
        ax.plot(self.hbin, self.model, '-')
        ax.set_xlabel('(noise - med) / smed')
        ax.set_ylabel('Probability density' if self.density else 'Count')
        close_figure(fig, savefig, show)


def estimate_rms(data: np.ndarray,
                 sigma: float | numbers.Number | str | None = 'hist'
                 ) -> FloatScalar | numbers.Number | None:
    """Estimate a noise level of a data array.
    Real numeric sigma values are returned as Python floats, preserving
    extended-precision NumPy floating scalars. Other numeric types and None
    pass through unchanged. When estimation is requested, data that squeeze
    to a scalar (including singleton images) are rejected. Numeric sigma or
    None bypasses estimation and this data-size restriction.

    Args:
        data (np.ndarray): Data array whose noise is estimated.
        sigma (float or numbers.Number or str or None): A numeric value
            to use directly, None, or Noise selection/estimation methods
            such as 'edge,neg,hist-pbcor'. Defaults to 'hist'.
            'med' returns ``sqrt(median(data**2) / C)`` for the selected
            pixels, using the same ``C = ndtri(0.75)**2`` as ``Noise.smed``.
            It assumes a zero center even when the sample median is nonzero.

    Returns:
        float or np.longdouble or numbers.Number or None: Computed noise
        is a Python float, with extended-precision scalars preserved.
        Supplied real noise levels, including integers, follow the same
        scalar policy. Other numeric types and None pass through unchanged.
    """
    if isinstance(sigma, (numbers.Real, np.floating, np.integer)):
        return _normalize_float(sigma, force_float=True)
    if sigma is None or isinstance(sigma, numbers.Number):
        return sigma

    if np.ndim(np.squeeze(data)) == 0:
        raise ValueError('sigma cannot be estimated from only one pixel.')

    n = Noise(data, sigma)
    if 'hist' in sigma:
        n.gen_histogram()
        n.fit_histogram()
        ave = n.mean
        noise = n.std
    elif 'med' in sigma:
        ave = 0
        noise = _median_scale(n.data)
    else:
        ave = n.m0
        noise = n.s0
    if np.abs(ave) > 0.2 * noise:
        warnings.warn('|mean| > 0.2sigma.', UserWarning)
    return _normalize_float(noise)


def _multiply_pb(data: np.ndarray, x: np.ndarray, y: np.ndarray,
                 R: RealScalar, r_out: RealScalar) -> np.ndarray:
    """Multiply an image or cube by an approximate Gaussian primary beam.

    Args:
        data: Numeric array with shape (ny, nx) or (nchan, ny, nx).
        x: Finite real 1D x offsets from the assumed PB center, length nx.
        y: Finite real 1D y offsets from the assumed PB center, length ny.
        R: Positive dimensionless outer radius r_out / r_p from gauss_pbcor
            (Noise.popt[2]), where r_p is the primary-beam HWHM.
        r_out: Positive outer radius of the footprint used for the noise fit,
            in the same spatial units as x and y. It is supplied explicitly,
            not inferred from the array shape or the plotting crop.

    Returns:
        np.ndarray: New array of the same shape, multiplied by
        B(x, y) = 2**(-R**2 * ((x/r_out)**2 + (y/r_out)**2)).
        One spatial pattern is broadcast across all channels. Inputs are
        not modified and nonfinite data pixels are not filled or removed.
        NumPy determines the arithmetic dtype; integer data can become
        floating point, and extended precision is retained without casting.

    Raises:
        TypeError: data is not a NumPy array.
        ValueError: Shapes, coordinate values, or PB parameters are unsuitable.

    Notes:
        Applying this to PB-corrected data approximately restores the
        pre-correction intensities. The assumed circular beam and center
        are intended for range estimation, not calibrated PB reconstruction.
    """
    if not isinstance(data, np.ndarray):
        raise TypeError('data must be a NumPy array.')
    if (data.ndim not in (2, 3) or 0 in data.shape
            or not np.issubdtype(data.dtype, np.number)):
        raise ValueError('data must be a nonempty numeric 2D or 3D array.')
    x, y = np.asarray(x), np.asarray(y)
    for coordinate, length, name in ((x, data.shape[-1], 'x'),
                                     (y, data.shape[-2], 'y')):
        if (coordinate.ndim != 1 or len(coordinate) != length
                or coordinate.dtype.kind not in 'iuf'
                or not np.all(np.isfinite(coordinate))):
            raise ValueError(f'{name} must be a finite real 1D coordinate array'
                             ' matching the spatial data axis.')
    _require_positive_real_scalar(R, 'R')
    _require_positive_real_scalar(r_out, 'r_out')
    radius_squared = (x[None, :] / r_out)**2 + (y[:, None] / r_out)**2
    pattern = np.exp2(-R**2 * radius_squared)
    return data * pattern


def estimate_ranges(data: np.ndarray, x: np.ndarray, y: np.ndarray,
                    sigma: RealScalar | None = None, *,
                    v: np.ndarray | None = None,
                    beam: BeamInput
                    | tuple[RealScalar | None, RealScalar | None]
                    | None = None,
                    pbcor: bool = False
                    ) -> tuple[FloatScalar,
                               FloatScalar | None,
                               FloatScalar | None]:
    """Estimate spatial and velocity limits of an image or cube.

    Fit noise to the full image or the first and last cube channels when
    sigma=None or pbcor=True. Use hist for uniform-noise data and hist-pbcor
    for PB-corrected data. Subtract the fitted mean when fitting is needed.
    PB preparation uses an approximate beam centered at zero. All preparation
    uses temporary arrays; input arrays and their dtypes are unchanged.

    Args:
        data (np.ndarray): Real image (ny, nx) or cube (nchan, ny, nx).
            Each axis requires at least two samples. Without PB preparation,
            noise should be approximately uniform.
        x (np.ndarray): Finite, uniformly spaced 1D x offsets from the
            intended center, matching the spatial data axis. May descend.
        y (np.ndarray): Finite, uniformly spaced 1D y offsets from the
            intended center, matching the spatial data axis. May descend.
        sigma (int or float or np.integer or np.floating or None, optional):
            Finite positive scalar noise level in the data units, or None to use
            the fitted standard deviation. For PB-corrected data, this is
            the noise before PB correction; a fit is still needed to obtain
            the PB parameter and mean. With pbcor=False and a supplied sigma,
            assume a zero baseline. Booleans are rejected. Defaults to None.
        v (np.ndarray, optional): Finite, uniformly spaced channel
            coordinates. Required for cubes and omitted for images.
            At least two channels are needed; may descend. Defaults to None.
        beam (list or tuple or np.ndarray, optional): [major, minor] FWHM
            lengths or [major, minor, pa]. Lengths use the same units as
            x and y; pa is unused. If beam or either FWHM length is None,
            use pixel-based defaults. Defaults to None.
        pbcor (bool, optional): Python bool; apply approximate PB weighting to
            PB-corrected data before detecting emission. The assumed PB
            center is x=y=0. Defaults to False.

    Returns:
        tuple: (rmax, vmin, vmax). rmax is a symmetric spatial half-width
        in the units of x and y. Velocity limits use the units of v and are
        returned in ascending order. An image returns None for both velocity
        limits. Computed scalars are Python floats, except np.longdouble
        results retain extended precision.

    Raises:
        TypeError: pbcor is not a Python bool, or data is not a NumPy array.
        ValueError: Data, axes, noise, beam, or the centered finite region
            are unsuitable.
        NoiseEstimationError: Automatic histogram noise estimation failed.
    """
    if not isinstance(pbcor, bool):
        raise TypeError('pbcor must be a boolean.')
    x, y, v = _validate_range_inputs(data, x, y, v)
    if sigma is not None:
        _require_positive_real_scalar(sigma, 'sigma')
    dx, dy = abs(x[1] - x[0]), abs(y[1] - y[0])
    min_area_pixels, spatial_margin = _get_minarea_margin(beam, dx, dy)
    full_radius = max((abs(x[0]) + abs(x[-1]) + dx) / 2,
                      (abs(y[0]) + abs(y[-1]) + dy) / 2)
    available_radius = _get_valid_radius(data, x, y, full_radius)
    if not pbcor and sigma is not None:
        return _estimate_ranges(data, x, y, sigma, v=v,
                                min_area_pixels=min_area_pixels,
                                spatial_margin=spatial_margin,
                                available_radius=available_radius)
    noise_data = data if data.ndim == 2 else data[[0, -1]]
    try:
        noise = Noise(data=noise_data, sigma='hist-pbcor' if pbcor else 'hist')
        noise.gen_histogram()
        noise.fit_histogram()
        _require_positive_real_scalar(noise.std, 'fitted noise')
    except (ValueError, RuntimeError, ArithmeticError) as exc:
        raise NoiseEstimationError(str(exc)) from exc
    if pbcor:
        pixels = np.count_nonzero(np.isfinite(noise_data),
                                  axis=None if data.ndim == 2 else (1, 2))
        if data.ndim == 3:
            pixels = np.mean(pixels)
        r_out = np.sqrt(pixels * dx * dy / np.pi)
        prepared = _multiply_pb(data, x, y, R=noise.popt[2], r_out=r_out)
        prepared -= noise.mean
    else:
        prepared = data - noise.mean
    if sigma is None:
        sigma = noise.std
    return _estimate_ranges(prepared, x, y, sigma, v=v,
                            min_area_pixels=min_area_pixels,
                            spatial_margin=spatial_margin,
                            available_radius=available_radius)
