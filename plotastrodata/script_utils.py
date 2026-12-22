"""Generate short, editable plotting scripts using existing plotastrodata APIs."""
import warnings
from pathlib import Path
from textwrap import indent

import numpy as np

from plotastrodata._lazy_exports import lazy_exports as _lazy_exports
from plotastrodata._type_utils import PathInput

__getattr__ = _lazy_exports(
    __name__,
    analysis_utils=('AstroData', 'AstroFrame'),
    noise_utils=('NoiseEstimationError',),
)


def _validate_fits_image(fitsimage: PathInput, *, ndim: int = 2) -> None:
    """Validate the header of a primary-HDU RA/Dec image or spectral cube.

    Internal callers use ndim=2 for an image or ndim=3 for a cube.
    Higher axes must be singleton. Read only the header and return None.
    Raise ValueError for unsuitable axes or nonpositive/nonfinite spatial
    pixel scales. No data pixels are loaded or modified.
    """
    from astropy.io import fits

    with fits.open(fitsimage, memmap=True) as hdus:
        h = hdus[0].header
        n = int(h.get('NAXIS', 0))
        if (n < ndim or h.get('NAXIS1', 0) < 2 or h.get('NAXIS2', 0) < 2
                or any(h[f'NAXIS{i}'] != 1 for i in range(ndim + 1, n + 1))
                or not str(h.get('CTYPE1', '')).upper().startswith('RA')
                or not str(h.get('CTYPE2', '')).upper().startswith('DEC')):
            raise ValueError(f'Expected a {ndim}D RA/Dec image'
                             ' in the primary FITS HDU.')
        if ndim == 3 and (
                h.get('NAXIS3', 0) < 2
                or not str(h.get('CTYPE3', '')).upper().startswith(
                    ('FREQ', 'VRAD', 'VELO', 'VOPT', 'FELO'))
                or str(h.get('CUNIT3', '')).strip().upper() not in
                ('HZ', 'M/S', 'KM/S')):
            raise ValueError('Expected at least two frequency'
                             ' or velocity channels on the third FITS axis,'
                             ' in Hz, m/s, or km/s.')
        from astropy.wcs import WCS
        from astropy.wcs.utils import proj_plane_pixel_scales

        scales = proj_plane_pixel_scales(WCS(h, naxis=2, fix=False).celestial)
        if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
            raise ValueError('Expected finite positive spatial pixel scales.')


def _write_script(source: str, output: Path, *, overwrite: bool = False
                  ) -> None:
    """Check Python syntax and write source, creating parent directories.

    Compilation does not execute the source. Existing scripts raise
    FileExistsError unless overwrite is True. SyntaxError is raised before
    directories or files are created when source is invalid. Other I/O
    errors propagate. output is a Path; return None.
    """
    compile(source, str(output), 'exec')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w' if overwrite else 'x') as stream:
        stream.write(source)


def _script_setup(fitsimage: Path, output: Path
                  ) -> tuple[float, float | None, float | None, str]:
    """Read a validated FITS file and return editable ranges and noise code."""
    from plotastrodata.analysis_utils import AstroData, AstroFrame
    from plotastrodata.noise_utils import NoiseEstimationError

    d = AstroData(fitsimage=str(fitsimage), sigma=None)
    AstroFrame().read(d)
    # Check the entire dataset, since edge channels alone may be constant.
    finite = np.isfinite(d.data)
    first = d.data.flat[finite.argmax()]
    if not np.any(d.data != first, where=finite):
        raise ValueError('Cannot generate a script for constant data. '
                         'At least two distinct finite values are required.')
    del finite
    cube = d.data.ndim == 3
    method = 'edge,hist-pbcor' if cube else 'hist-pbcor'
    note = ('  # First and last channels; adjust if they contain emission.'
            if cube else '')
    noise = f"""# Noise visualization
n = Noise(data=d.data, sigma={method!r}){note}
n.gen_histogram()
n.fit_histogram()
print(f'Noise (mean, std): {{n.mean:.3e}}, {{n.std:.3e}}')
n.plot_histogram(savefig={str(output.with_name(output.stem + '_noise.png'))!r}, show=False)

d.sigma = n.std  # A float number in the data unit is acceptable."""
    try:
        limits = d.estimate_ranges(pbcor=True)
    except NoiseEstimationError as exc:
        rmax = max(np.max(np.abs(d.x)), np.max(np.abs(d.y)))
        vmin, vmax = (d.v.min(), d.v.max()) if cube else (None, None)
        reason = 'Using 1% of the absolute peak as a provisional sigma.'
        assignment = ('import numpy as np\n'
                      'peak = np.max(np.abs(d.data), '
                      'where=np.isfinite(d.data), initial=0)\n'
                      'd.sigma = 0.01 * float(peak)')
        warnings.warn(f'Automatic noise estimation failed ({exc}). '
                      f'Using rounded data limits. {reason}'
                      ' Edit the generated script.',
                      UserWarning, stacklevel=3)
        noise = (f'# Automatic noise estimation failed.\n# {reason}\n'
                 '# Adjust sigma or uncomment the noise fit below.\n'
                 + assignment + '\n\n' + indent(noise, '# '))
        limits = (rmax, vmin, vmax)

    rmax, vmin, vmax = (float(f'{value:.3g}') if value is not None else None
                        for value in limits)
    return rmax, vmin, vmax, noise


def generate_image_script(fitsimage: PathInput,
                          output: PathInput | None = None,
                          *, overwrite: bool = False) -> Path:
    """Write an editable noise, Gaussian-fit, and 2D image plotting script.

    Generation reads the primary FITS image and calls
    AstroData.estimate_ranges(pbcor=True) to fit noise and estimate the
    spatial half-width. It does not execute the generated script or modify
    the input FITS file.
    The generated script uses the existing AstroData, AstroFrame, Noise,
    and PlotAstroData APIs directly, following example.py.

    Args:
        fitsimage (PathInput): A primary-HDU RA/Dec image with at least
            two pixels on each spatial axis. Any higher axes must be singleton.
            Noise and range estimation assume PB-corrected intensities.
        output (PathInput | None): Script path with a .py suffix. Defaults
            to <input stem>_image.py in the current working directory.
            Relative paths are resolved at generation time.
        overwrite (bool): Allow replacing an existing script. Defaults to
            False. This option does not control figure overwriting.

    Returns:
        Path: Absolute path of the written script.

    Raises:
        TypeError: overwrite is not a Python bool.
        ValueError: The output path, image axes, spatial pixel scales, or
            centered finite fitting region are unsuitable, or the input has
            fewer than two distinct finite values.
        FileExistsError: The script exists and overwrite is False.
        OSError: The input cannot be read or the script cannot be written.

    Warns:
        UserWarning: If noise estimation fails, the script uses rounded data
            limits, comments out the noise fit and sets an editable provisional
            sigma to 1% of the absolute peak.

    Notes:
        Generation estimates rmax and writes it directly into the fitting
        and plotting frames, rounded to three significant digits as a
        Python float literal with an inline comment. Edit it in the script
        to change either field; no runtime range-selection helper is added.

        The generated script reads the full image with sigma=None, fits
        a hist-pbcor noise model, and saves <script stem>_noise.png. It then
        reads a separate cropped image with the fitted noise level and calls
        gaussfit2d(progressbar=True). It prints the sky center and east/north
        position uncertainties in arcsec, then centers the 2D image on the
        fitted sky position and saves <script stem>.png.
        Both PNGs are beside the script and follow the existing plotting
        methods' overwrite behavior. Noise statistics print with .3e format.
        Changing the generated noise fit does not recompute the inline range.
        Plotting uses stretch='log', show=False, and the default fonts,
        beam, and contour levels. Edit these choices directly in the script.
    """
    if not isinstance(overwrite, bool):
        raise TypeError('overwrite must be a boolean.')
    fitsimage = Path(fitsimage).resolve()
    output = Path(output or f'{fitsimage.stem}_image.py').resolve()
    if output.suffix != '.py':
        raise ValueError('output must have a .py suffix.')
    _validate_fits_image(fitsimage)
    rmax, _, _, noise = _script_setup(fitsimage, output)
    source = f'''from plotastrodata.analysis_utils import AstroData, AstroFrame
from plotastrodata.noise_utils import Noise
from plotastrodata.plot_utils import PlotAstroData


# Read the image
d = AstroData(fitsimage={str(fitsimage)!r}, sigma=None)  # Estimate noise below.
f = AstroFrame()
f.read(d)

{noise}

# 2D Gaussian fitting
d_fit = AstroData(fitsimage={str(fitsimage)!r}, sigma=d.sigma)
f_fit = AstroFrame(rmax={rmax!r})  # Spatial half-width (arcsec); adjust the fit region here.
f_fit.read(d_fit)
fit = d_fit.gaussfit2d(progressbar=True)
print('Gaussian center:', fit['center'])
print('Center uncertainties (east, north; arcsec):', fit['perr'][1:3])

# 2D image
p = PlotAstroData(rmax={rmax!r}, center=fit['center'])  # Spatial half-width (arcsec); adjust as needed.
p.add_color(**d.todict(), stretch='log')
p.add_contour(**d.todict(), colors='r')
p.set_axis_radec(nticksminor=5)
p.savefig({str(output.with_suffix('.png'))!r}, show=False)
'''
    _write_script(source, output, overwrite=overwrite)
    return output


def generate_cube_script(fitsimage: PathInput,
                         output: PathInput | None = None,
                         *, overwrite: bool = False) -> Path:
    """Write noise, line-profile, channel-map, and moment-map plotting code.

    Use the existing AstroData, AstroFrame, Noise, plotprofile, and
    PlotAstroData APIs, following the line-profile and 3D channel-map
    sections of example.py. Generation reads the FITS header and cube
    pixels and calls AstroData.estimate_ranges(pbcor=True) to fit
    edge-channel noise and estimate emission ranges. It does
    not execute the generated script or modify the input FITS file.

    Args:
        fitsimage (PathInput): Primary-HDU RA/Dec spectral cube with at least
            two pixels on each spatial axis and two frequency or velocity
            channels on axis 3, in Hz, m/s, or km/s. Higher axes must be
            singleton. Noise and range estimation assume PB-corrected
            intensities. Running the generated flux profile assumes Jy/beam
            intensities and requires a complete beam and spatial pixel sizes.
        output (PathInput | None): Script path with a .py suffix. Defaults
            to <input stem>_cube.py in the current working directory.
            Relative input and output paths are resolved at generation time.
        overwrite (bool): Permit replacing an existing script. Defaults to
            False. This does not control figure overwriting.

    Returns:
        Path: Absolute path of the written script.

    Raises:
        TypeError: overwrite is not a Python bool.
        ValueError: The output suffix, cube axes, spatial pixel scales, or
            centered finite spatial region are unsuitable, or the input has
            fewer than two distinct finite values.
        FileExistsError: The script exists and overwrite is False.
        OSError: The input cannot be read or the script cannot be written.

    Warns:
        UserWarning: If noise estimation fails, the script uses rounded data
            limits, comments out the noise fit and sets an editable provisional
            sigma to 1% of the absolute peak.

    Notes:
        The script reads the full cube with sigma=None. Noise uses
        edge,hist-pbcor (first and last spectral channels); the fitted
        standard deviation is reused for colors and contours. Statistics
        print with .3e format and the histogram is saved as
        <script stem>_noise.png beside the script.

        A separate AstroData instance reuses the loaded cube and is read
        through AstroFrame to crop it to the estimated spatial and velocity
        ranges, written directly in the script with inline comments.
        plotprofile integrates flux over that crop with a circle whose
        diameter is four times rmax, enclosing the entire square. Flux
        integration assumes Jy/beam intensities and requires beam metadata
        and spatial pixel sizes. The single-panel profile is saved as
        <script stem>_profile.png at intrinsic channel spacing.

        Generation estimates rmax, vmin, and vmax and writes them into
        both frames as Python float literals rounded to three significant
        digits, with inline comments. Edit them in the generated script
        to change the profile or channel-map region. Changing its noise
        fit does not recompute these values.

        Both profile and channel maps use the selected ranges at intrinsic
        channel spacing, without skipping or binning. They plot original
        PB-corrected data about the FITS reference center. The generated
        noise visualization still uses the full spatial footprint.

        Channel maps use stretch='log' and show=False, with default fonts,
        beams, contours, and channel layout. Edit these choices directly.
        Channel-map pages are saved beside the script as <script stem>.png;
        multiple pages receive _0, _1, ... suffixes before .png, following
        PlotAstroData.savefig. Existing figures may be overwritten.

        After channel maps, the cropped cube calls AstroData.moment
        with 3-sigma cube and integrated-intensity thresholds. Two separate
        figures show moments 1 and 2 with linear colors and moment-0 contours
        at [3, 6, 12, 24, 48, 96] times sigma_mom0. Moment 1 uses a blue-red
        colormap; both colorbars use cbformat='%.1f'. They are saved as
        <script stem>_mom01.png and
        <script stem>_mom02.png beside the script. Moment ranges follow the
        crop frame; changing that frame changes the moment calculation.
        After calculation, d_crop is reused as a 2D image: data and sigma
        are replaced for each contour/color call through d_crop.todict().
        The moment arrays remain NumPy arrays, and sigma_mom0 is a Python
        float except that np.longdouble retains extended precision. The
        final data is the mom2 array, sigma is None, and v is None. The
        original cube d is unchanged.
    """
    if not isinstance(overwrite, bool):
        raise TypeError('overwrite must be a boolean.')
    fitsimage = Path(fitsimage).resolve()
    output = Path(output or f'{fitsimage.stem}_cube.py').resolve()
    if output.suffix != '.py':
        raise ValueError('output must have a .py suffix.')
    _validate_fits_image(fitsimage, ndim=3)
    rmax, vmin, vmax, noise = _script_setup(fitsimage, output)
    source = f"""from plotastrodata.analysis_utils import AstroData, AstroFrame
from plotastrodata.noise_utils import Noise
from plotastrodata.plot_utils import PlotAstroData, plotprofile


# Read the cube
d = AstroData(fitsimage={str(fitsimage)!r}, sigma=None)  # Estimate noise below.
f = AstroFrame()
f.read(d)

{noise}

# Line profile
d_crop = AstroData(**d.todict())
f_crop = AstroFrame(rmax={rmax!r},  # Spatial half-width (arcsec); adjust as needed.
                    vmin={vmin!r}, vmax={vmax!r},  # Velocity range (km/s); adjust as needed.
                    )
f_crop.read(d_crop)
plotprofile(**d_crop.todict(), xlist=[0], ylist=[0],
            ellipse=[4 * f_crop.rmax, 4 * f_crop.rmax, 0],  # Circle enclosing the cropped square.
            flux=True,
            savefig={str(output.with_name(output.stem + '_profile.png'))!r},
            show=False,
            )

# 3D channel maps
p = PlotAstroData(v=d.v, center=d.center,
                  rmax={rmax!r},  # Spatial half-width (arcsec); adjust as needed.
                  vmin={vmin!r}, vmax={vmax!r},  # Velocity range (km/s); adjust as needed.
                  )
p.add_color(**d.todict(), stretch='log')
p.add_contour(**d.todict(), colors='r')
p.set_axis()
p.savefig({str(output.with_suffix('.png'))!r}, show=False)

# Moment maps over the crop frame's spatial and velocity ranges
d_crop.moment(threshold_cube=3, threshold_mom0=3)  # Noise multiples; adjust as needed.
d_crop.v = None  # The moment maps are 2D images.

# Moment 1 with moment-0 contours
p = PlotAstroData(rmax=f_crop.rmax, center=d_crop.center)
d_crop.data = d_crop.mom0
d_crop.sigma = d_crop.sigma_mom0  # sigma * abs(dv) * sqrt(number of channels).
p.add_contour(**d_crop.todict(), levels=[3, 6, 12, 24, 48, 96], colors='k')
d_crop.data = d_crop.mom1
d_crop.sigma = None
p.add_color(**d_crop.todict(), stretch='linear', cmap='RdBu_r', cbformat='%.1f',
            cblabel=r'Moment 1 (km s$^{{-1}}$)')
p.set_axis_radec(nticksminor=5)
p.savefig({str(output.with_name(output.stem + '_mom01.png'))!r}, show=False)

# Moment 2 with moment-0 contours
p = PlotAstroData(rmax=f_crop.rmax, center=d_crop.center)
d_crop.data = d_crop.mom0
d_crop.sigma = d_crop.sigma_mom0  # sigma * abs(dv) * sqrt(number of channels).
p.add_contour(**d_crop.todict(), levels=[3, 6, 12, 24, 48, 96], colors='k')
d_crop.data = d_crop.mom2
d_crop.sigma = None
p.add_color(**d_crop.todict(), stretch='linear', cbformat='%.1f',
            cblabel=r'Moment 2 (km s$^{{-1}}$)')
p.set_axis_radec(nticksminor=5)
p.savefig({str(output.with_name(output.stem + '_mom02.png'))!r}, show=False)
"""
    _write_script(source, output, overwrite=overwrite)
    return output
