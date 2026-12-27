Conventions and usage notes
===========================

Runtime outputs
---------------

Computed scalar results use Python ``float``, ``int``, and ``bool``.
The shared alias ``FloatScalar`` in ``plotastrodata._type_utils`` means
``float | np.longdouble`` and describes computed floating scalar outputs.
Extended-precision NumPy floating scalars, such as ``np.longdouble``, are
preserved. Arrays, including zero-dimensional arrays, remain arrays; the
normalization policy does not change their dtypes. Numerical operations such
as brightness-temperature conversion may promote their input dtype.
Generic container and pass-through helpers do not recursively convert inputs.
Integer constants remain integers. ``Mrot3d`` returns a NumPy array.
Internal calculations need no scalar normalization. Plotly HTML export uses
a separate payload with extended-precision values converted to float64;
``plot3d(return_data_layout=True)`` preserves their in-memory precision.

``GaussianShape`` in ``plotastrodata._type_utils`` is
``tuple[FloatScalar, FloatScalar, FloatScalar]``, ordered as
``(major_fwhm, minor_fwhm, position_angle)``. The position angle is in
degrees in the relevant data frame. Gaussian convolution and deconvolution
return this tuple; input helpers may accept broader containers.

Shared input aliases in ``plotastrodata._type_utils`` are
``IntegerScalar = int | np.integer``, ``FloatInput = float | np.floating``,
and ``PathInput = str | os.PathLike[str]``. They describe accepted input
types without performing validation or coercion. ``FloatInput`` includes
ordinary NumPy floating scalars, while ``FloatScalar`` describes normalized
floating outputs. Integer validation still rejects boolean values.

Importing these plain aliases does not load Pydantic. The configuration
aliases ``ValidatedFloat``, ``ValidatedBeamTriple``, and ``ValidatedBeams``
are defined in ``plotastrodata._validated_types``; importing that module loads
Pydantic. ``ValidatedFloat`` preserves ``np.longdouble`` values and
delegates other inputs to Pydantic for validation and coercion.

Integer counts and input validation
-----------------------------------

Counts checked as integers accept Python ``int`` and NumPy integer scalars.
They reject Python/NumPy booleans, floating values (including ``2.0``), NaN,
infinity, and arrays (including ``np.array(2)``). Invalid values raise
``ValueError``; validation does not round, clamp, or convert them.

* Positive counts include interpolation factors, bin widths, spatial skips,
  channel-map rows/columns, velocity skips, minor-tick subdivision counts,
  histogram ``normalize(bins=...)``, and MCMC steps, temperatures, trials,
  and core counts.
* Zero is allowed for ``veldigit``, MCMC ``nburnin``, and
  ``plotprofile(nrows=0)`` (automatic layout).
* ``nwalkersperdim`` and the inverse-real-FFT ``nx`` must be at least two.
  ``nburnin`` must also be smaller than ``nsteps``; ``nx`` must match the
  half-spectrum length. Walker counts below two raise ``ValueError`` rather
  than being replaced by two.

These rules concern integer count arguments, not every numerical setting.
Signed channel indices retain normal negative-index selection.
Explicit histogram edges override unused ``normalize`` bin counts.
Binning can still reduce oversized valid widths to the available axis sizes;
this is separate from input-type validation.

Minor ticks accept explicit position lists or positive integer subdivision
counts; subdivision generation needs at least two major ticks. The count is
validated when ``PlotAxes2D`` is constructed.

Zero-dimensional arrays
-----------------------

Input acceptance and output normalization are separate rules. A NumPy scalar
such as ``np.float64(2)`` differs from a zero-dimensional array such as
``np.array(2.0)``. There is no universal conversion between them.

.. list-table:: Context-specific behavior
   :header-rows: 1
   :widths: 35 65

   * - Operation
     - Treatment of zero-dimensional arrays
   * - Integer counts and finite-real-scalar checks
     - Reject arrays, even when their contained value is valid.
   * - ``AstroFrame.pos2xy`` position collections
     - Reject numeric and string 0D arrays; pass a scalar string or numeric pair.
   * - Coordinate parsing with ``coord2xy``
     - Accept a 0D string array as one coordinate and return offsets of shape
       ``(2,)``. ``xy2coord`` returns a string for a single coordinate pair.
   * - Overlay-value broadcasting
     - Extract and repeat the contained NumPy value, retaining its scalar
       dtype. Sequence entries are not recursively unwrapped.
   * - ``Stretcher.do/undo`` and numerical noise densities
     - Retain 0D array output with the computed dtype, including at analytic
       zero limits. Arithmetic can promote the dtype before normalization.
   * - Image data and noise estimation
     - ``AstroData`` rejects scalar/0D datasets. Trimming and noise estimation
       reject data that squeeze to a scalar when an image or noise estimate is
       required. Supplying numeric sigma or ``None`` bypasses estimation.

Generic pass-through helpers do not unwrap arrays or recursively normalize
containers. Specialized numerical and coordinate-shape branches remain local
so their rules do not change when validation helpers are shared.

Finite real scalar inputs
-------------------------

Scalar-only checks for slice length/spacing, scalebar length, resolved
``Jy2K`` beam/frequency values, fitting sigma, and 3D opacity accept finite
Python ``int``/``float`` and NumPy integer/floating scalars. Booleans, complex
values, strings, and arrays (including zero-dimensional arrays) fail these
checks with ``ValueError``. Validation does not convert or narrow values,
including ``np.longdouble``. Existing Pydantic coercion of annotated
configuration fields remains separate from these checks.

Range and optional-value rules depend on the argument: ``AstroData.slice``
requires an explicit positive ``length``; zero and negative lengths are
rejected. Spacing and supplied noise must also be positive. Opacity includes
zero and one, and Gaussian fitting still accepts ``sigma=None`` for estimation.
FITS spectral output still accepts ``restfreq=None`` or zero to retain
velocity coordinates; ``Jy2K`` requires a positive resolved frequency.
These scalar rules do not replace array-valued checks or numerical masks.

Data and coordinates
--------------------

The usual array orders are ``(y, x)`` for images, ``(v, y, x)`` for cubes,
and ``(v, x)`` for position-velocity (PV) diagrams. Coordinate arrays must
match the corresponding dimensions. Selecting ``channelnumber`` retains a
singleton channel axis, ``(1, ny, nx)``, in the plotting data.

In PV mode, ``AstroFrame`` and ``PlotAstroData`` skip sky-center detection.
An explicit ``center`` is retained without shifting the PV offsets.

To get the processed coordinates without loading image pixels or beam tables,
set the frame's ``fitsimage`` and call ``read_grid()``::

    frame = AstroFrame(fitsimage="cube.fits", vsys=2., vmin=-5., vmax=5.)
    x, y, v = frame.read_grid(xskip=2, yskip=2)

The method applies the frame's limits, axis order and spatial sampling.
It returns ``v=None`` for an image without a spectral axis. In PV mode,
``v`` follows processed y before quadrant averaging, so it contains positions
when ``swapxy=True``. Use ``restfreq`` to override the FITS rest frequency.

When ``fitsimage`` is supplied without an explicit ``v``, ``PlotAstroData``
uses this header-only path to plan panels. The header dimensions are checked
at this stage. Problems with the pixel data may only become apparent when
a plotting layer or ``AstroFrame.read()`` loads the image.

Use an unrotated FITS file for automatic sky-center detection. The frame
and plot constructors use the original header reference position, which can
differ from the image center after WCS rotation.

For a rotated image, pass the file to ``AstroData``. With all four spatial
CD matrix entries present, ``AstroFrame.read()`` recenters the grid and
interpolates the pixels onto it. To use the resulting sky center, read
without a frame center or reference file, then pass ``d.center`` to the plot::

    from plotastrodata.analysis_utils import AstroData, AstroFrame
    from plotastrodata.plot_utils import PlotAstroData

    d = AstroData(fitsimage='example_data/test2D_2.fits', sigma=5e-3)
    AstroFrame().read(d)
    p = PlotAstroData(center=d.center)
    p.add_color(**d.todict())

If you know the desired sky position, supply it as ``center`` to both
the frame and the plot. The :doc:`example` notebook demonstrates this
with B1950 and ICRS coordinates. PV diagrams assume no spatial CD matrix.

Spatial offsets are in arcseconds for ``dist=1``, or au when ``dist`` is the
source distance in parsecs. Velocities are in km/s and rest frequencies in Hz.
FITS writing converts spatial units back to degrees even without a sky center.

``AstroFrame(swapxy=True).read(d)`` transposes the last two data axes,
exchanges the processed x/y coordinates, and transforms the stored beam angle
to ``90 - bpa``. It reports the changed axis order once per read.
``AstroData`` does not track or undo swaps: later analysis and FITS writing
apply their normal axis assumptions to the current data. In PV mode, ``v``
and ``dv`` follow processed y even if it now contains positions.

For PV plots, an effective beam uses the actual velocity spacing before
its angle is transformed. ``beam_org`` preserves the original sky beam.
Most external uses need one dataset; PlotAstroData also uses multiple datasets
internally, whose processed coordinate grids must agree.
``todict()`` does not copy contained lists or arrays.

Overlays and display
--------------------

Angles are degrees from the original data +y axis toward +x. Apply additional
rotation in that frame before ``swapxy``, which exchanges direction components
(equivalently, ``90 - angle``). ``xflip`` and ``yflip`` affect only the display.
Regions, lines, arrows, and polarization segments follow this convention.
``add_beam`` always accepts processed-frame angles, including explicit beams;
an already transformed beam must not be swapped again.

Sky-coordinate positions require a center, are scaled by ``dist``, and are
exchanged under ``swapxy``. Relative numeric positions refer to the displayed
axes: 0 is left/bottom and 1 is right/top. They are never exchanged, including
``beampos``. RGB display uses lower origin and pixel-edge extents to align
with color and contour maps. RGB and 3D coordinate grids compare their
intervals with the first interval, using ``rtol=1e-5, atol=0``; descending
coordinates are allowed.

``PlotAstroData.add_rgb`` normalizes the red, green and blue arrays separately.
To inspect one channel, pass its array and required zero-based index to
``Stretcher.normalize_rgb(data, i)``. For example, to compare the same image
under three different upper limits::

    from plotastrodata.plot_utils import Stretcher

    st = Stretcher(stretch=["linear"] * 3, vmin=0, vmax=[1, 2, 4])
    red, green, blue = [st.normalize_rgb(image, i) for i in range(3)]

Missing limits use the finite extrema after stretching. Equal limits map
valid pixels to zero. A nonfinite input or stretch result becomes NaN.
The output retains the input shape and the source array is unchanged.

``add_scalebar`` requires a finite positive ``length`` in horizontal data-axis
units. PV diagrams do not support scalebars, regions, lines, arrows, or segment
maps. Relative markers and text remain available.
``add_segment`` uses a dimensionless quiver scale relative to the displayed
x pixel spacing; see its API description for amplitude normalization.

Using ``with`` is optional for ``PlotAstroData``. A successful ``savefig()``
already closes all figures the instance created. If you skip saving, you
can call ``p.close()`` yourself. Otherwise, Matplotlib may keep those figures
open even after ``p`` goes out of scope.

In a loop, use ``with`` to close every page at the end of each iteration,
even if plotting or saving raises an exception::

    with PlotAstroData(fitsimage='image.fits', rmax=5) as p:
        p.add_color(fitsimage='image.fits')
        p.savefig('image.png')

Figures you supply yourself stay open after ``savefig()``, ``close()``, and
block exit.

Supply both ``fig`` and ``ax`` to ``PlotAstroData``, or omit both. Supplied
axes support one panel on one page. In an animation, clear the figure (including
colorbar axes), create a new axes, and pass the pair for each frame, as in the
gallery example.

R.A./Dec. tick formatting requires ``dist=1`` and non-PV data; ``swapxy`` is
supported. ``plot3d`` requires ``dist=1``, ``swapxy=False``, a non-PV cube,
uniformly spaced axes, and a finite positive scalar sigma. Its coordinates
are ascending to retain a right-handed system; display flips do not reverse
its axes.

Noise, fitting, and FITS regeneration
-------------------------------------

For the selected pixels, ``Noise`` stores the mean and standard deviation
as ``m0`` and ``s0``, and the median and robust dispersion as ``med`` and
``smed``.

.. math::

   \mathrm{smed} = \sqrt{\frac{\mathrm{median}((x-\mathrm{med})^2)}{C}},
   \qquad C = [\Phi^{-1}(0.75)]^2 \approx 0.4549364231.

For a standard normal variable :math:`Z`, the median of :math:`Z^2` is
:math:`C`. The interval from :math:`-\sqrt{C}` to :math:`\sqrt{C}` contains
50% of the probability, leaving 25% in each tail. The cumulative probability
at the upper endpoint is therefore 75%. SciPy's ``ndtri(p)`` returns the
standard normal quantile :math:`\Phi^{-1}(p)`, so ``C = ndtri(0.75)**2``.

For an even sample, ``smed`` averages the two middle squared deviations
before taking the square root. For middle absolute deviations
``a`` and ``b``, the implementation uses ``hypot(a, b) / sqrt(2 * C)`` to
avoid overflow or underflow from squaring.

``estimate_rms(data, sigma='med')`` uses the same normalization with zero
as the assumed center. A constant offset can therefore change this estimate
while leaving ``smed`` unchanged.

Histogram generation and fitting use ``(data - med) / smed``, with a default
range of ``(-3.5, 3.5)`` in these scaled units. Final ``mean`` and ``std``
come from the fit, converted back using ``med`` and ``smed``.
Ordinary scalar statistics are Python floats. Extended-precision NumPy
floating scalars are preserved.
Zero ``smed``, including for quantized or mostly constant data, raises
``ValueError`` when generating a histogram. A fitted width within 1% of its
lower bound warns that noise may be overestimated; try ``'iter,hist'``,
``'neg,hist'``, or ``'out,hist'`` and inspect the fit.

Histogram fitting supports unweighted histograms with equally spaced bins.
Both ``density=True`` and ``density=False`` are supported; fitting uses the
underlying counts in either case. Explicit uneven edges and weights are
rejected. Widths are compared with their mean using ``rtol=1e-5, atol=0``
to accommodate float32 rounding. This reference differs from the first-interval
reference used for RGB and 3D coordinates.
Histogram validation distinguishes malformed edge arrays (not 1D, too few
values, or nonfinite values), invalid intervals (nonfinite or nonpositive
widths), and finite positive but unequal widths. These failures have distinct
``ValueError`` messages. Finite edges can still produce nonfinite differences
through subtraction overflow, so interval validation is necessary too.
The ``edges`` argument of ``noise_utils.normalize`` is keyword-only.

``gaussfit1d`` and ``gaussfit2d`` default to ``sigma=None``: they print a notice
and estimate noise from residuals of an initial fit. Returned scalar sigma is
a float, preserving extended precision; array-valued sigma retains its dtype.

An explicit ``restfreq`` takes precedence over header frequencies. Header
lookup prefers ``RESTFRQ`` to ``RESTFREQ``. For ``Jy2K``, complete header beam
sizes override explicit ``bmaj``/``bmin``; otherwise available pixel-size
metadata supplies a fallback beam area. This beam precedence is independent
of the frequency precedence.

Using ``with`` is optional for ``FitsData``. The first read opens the FITS file,
and subsequent reads share the same HDU list. You can call ``fd.close()``
yourself or leave cleanup to garbage collection, whose timing can vary.

When reading many files, use ``with`` to close each HDU list as soon as the
block ends, even if a read raises an exception::

    from plotastrodata.fits_utils import FitsData

    with FitsData("cube.fits") as fd:
        header = fd.get_header()
        data = fd.get_data()
        beam = fd.get_beam()

Closing releases the cached image and retains metadata.
The next request that needs the file reopens it. Arrays you already hold
remain usable and may keep a memory mapping alive until released.

``FitsData.get_header()`` and ``get_center()`` read only the primary header.
``get_data()`` loads the image without accessing the beam table.
The first ``get_beam()`` call checks for a ``BEAMS`` extension without loading
the image. If present, the row closest to the median beam area takes
precedence over the primary header, regardless of getter order. Otherwise,
the beam comes from the header. To change distance scaling after the first
beam request, call ``gen_beam(dist=...)``.

``FitsData.get_data`` returns cached data. Its arguments are used only if data
have not yet been generated. Call ``gen_data`` to change conversion options::

    with FitsData("image.fits") as fd:
        fd.gen_data(Tb=True)
        temperature = fd.get_data()
        fd.gen_data(Tb=False)
        original_units = fd.get_data()

Temperature and logarithmic conversions leave the source HDU array unchanged.
Repeated temperature conversion starts from that source and does not compound
the factor. Integer input is promoted when needed for temperature conversion.

For inverse real FFTs, supply the original x-axis sample count via ``nx`` when
needed to distinguish odd and even lengths; the half-spectrum alone does not
uniquely specify the original length. See the FFT API for individual signatures.

Line-profile flux units
-----------------------

``AstroData.profile(flux=False)`` averages pixels within each selected
ellipse and retains the input intensity units. Omitting ``ellipse`` selects
the nearest pixel at each position.

With ``flux=True``, pixels are summed for each channel:

* With a complete beam (major size, minor size, and position angle), data
  are assumed to be Jy/beam. The sum is multiplied by the spatial pixel
  area divided by the Gaussian beam area to return Jy. Missing x/y pixel
  sizes raise ``ValueError``.
* If any beam entry is ``None``, data are assumed to be Jy/pixel. The sum
  is returned without beam-area conversion; x/y pixel sizes are not needed
  for conversion. A message is printed once per call to explain this
  assumption. Input units are not detected automatically.

For example, for a cube in Jy/pixel with no beam metadata::

    v, profiles, fits = d.profile(
        xlist=[0.0], ylist=[0.0], ellipse=[1.0, 1.0, 0.0], flux=True)

The ellipse sizes use the same units as the spatial grids. With
``ninterp > 1``, the sum uses interpolated pixels; the beam-free case does
not apply a pixel-area correction for interpolation. Use ``ninterp=1``
to sum the original Jy/pixel samples.

Gaussian fit deconvolution
--------------------------

``AstroData.gaussfit2d()`` adds ``deconvolved`` (intrinsic
major FWHM, minor FWHM, PA) and ``deconvolution_status`` to the result.
The existing ``popt``, ``perr``, ``model``, ``residual``, and ``center`` still
describe the observed fit. Deconvolution is attempted automatically.

Status is ``success`` for a Gaussian solution (including zero-width limits),
``unresolved`` when no Gaussian solution exists, ``missing_beam`` when any
beam entry is None, or ``unsupported_pv`` for PV data. The intrinsic result
is None unless successful. Invalid complete beam metadata raises ValueError.
No deconvolved uncertainties or statistical upper limits are calculated.

The processed ``self.beam`` and fitted widths must share units and axes.
No additional swap or display-flip correction is applied. For example::

    fit = d.gaussfit2d()
    if fit['deconvolution_status'] == 'success':
        major, minor, pa = fit['deconvolved']

Import locations
----------------

Import functions and classes from the modules that define them. For example,
use ``analysis_utils.AstroData``, ``fits_utils.Jy2K``,
``coord_utils.coord2xy``, ``fitting_utils.gaussfit1d`` and
``other_utils.close_figure``. Importing ``analysis_utils`` does not load
Matplotlib. The ``close_figure`` function loads pyplot when called.
``isdeg`` is defined in ``fits_utils``, where it checks FITS angular-unit strings.
Import ``nearest_index``, ``trim``, ``to4dim``, ``filled2d``, ``RGIxy``, and ``RGIxyv`` from
``grid_utils``. The interpolation functions load SciPy when called.
Validated configuration aliases are defined in ``_validated_types``,
separately from plain types.

``analysis_utils`` exposes ``AstroData``, ``AstroFrame`` and ``quadrantmean``.
Its private ``_analysis_helpers`` module validates moment inputs and shared
grids and prepares positions, profile ellipses and per-dataset values.

``_plot_helpers`` handles figure and axes validation, profile layouts,
R.A./Dec. ticks, and channel-map preparation with ``_reform_grid`` and
``_reform_data``.
Both 2D and 3D plotting validate noise levels with
``_validation_utils._require_positive_real_scalar``.
Importing ``plot_utils`` loads Matplotlib and both plotting helper modules,
including ``_plot3d_helpers`` for surface construction and HTML export.
Only ``plot3d`` loads Plotly and scikit-image, after initial input validation.
Private sampler callbacks, convergence calculations and Gaussian-shape calculations live in
``_fitting_helpers``; ``EmceeCorner`` and ``logp`` are in ``fitting_utils``.
Private histogram validation, robust noise scaling, primary-beam multiplication
and emission-range preparation are grouped in ``_noise_helpers``.
