"""FITS grid reads must agree with full reads without materializing pixels."""
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from plotastrodata.analysis_utils import AstroData, AstroFrame
from plotastrodata.fits_utils import FitsData

EXAMPLES = Path(__file__).resolve().parents[1] / 'example_data'


@pytest.mark.parametrize('name, options', [
    ('2D', {}),
    ('2D', {'quadrants': '24'}),
    ('3D', {'vsys': 0.25, 'vmin': -2., 'vmax': 3.}),
    ('PV', {'pv': True, 'dist': 2.}),
])
@pytest.mark.parametrize('swap', [False, True])
def test_read_grid_matches_read(name, options, swap):
    path = EXAMPLES / f'test{name}.fits'
    f = AstroFrame(fitsimage=path, swapxy=swap, rmax=.7, **options)
    d = AstroData(fitsimage=path, sigma=None)
    f.read(d, xskip=2, yskip=3)
    for actual, expected in zip(f.read_grid(xskip=2, yskip=3), (d.x, d.y, d.v)):
        np.testing.assert_equal(actual, expected)


def test_rotated_cube_without_pixels(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt
    from plotastrodata.plot_utils import PlotAstroData

    path = tmp_path / 'rotated.fits'
    h = fits.getheader(EXAMPLES / 'test3D.fits')
    h['CRPIX1'], h['CRPIX2'] = 3., 2.
    h['CUNIT3'], h['CTYPE3'] = 'm/s', 'VRAD'
    h['CRVAL3'], h['CDELT3'] = 3000., -1000.
    step = h['CDELT2']
    h['CD1_1'], h['CD1_2'] = -.8 * step, .6 * step
    h['CD2_1'], h['CD2_2'] = .6 * step, .8 * step
    fits.writeto(path, np.zeros((1, 7, 5, 6)), h)
    frame = AstroFrame(fitsimage=path, vsys=1.)
    d = AstroData(fitsimage=path, sigma=None)
    frame.read(d)
    np.testing.assert_array_equal(d.v, np.arange(-4., 3.))

    def forbidden(*args, **kwargs):
        pytest.fail('Grid lookup requested image data or HDU extensions')

    monkeypatch.setattr(fits.PrimaryHDU, 'data', property(forbidden))
    monkeypatch.setattr(FitsData, 'gen_hdu', forbidden)
    monkeypatch.setattr(FitsData, '_rotate_cd', forbidden)
    for actual, expected in zip(frame.read_grid(), (d.x, d.y, d.v)):
        np.testing.assert_equal(actual, expected)
    p = PlotAstroData(fitsimage=path, vsys=1., vskip=2, nrows=2, ncols=2)
    try:
        np.testing.assert_array_equal(p.v, d.v[::2])
    finally:
        for fig in p.figs:
            plt.close(fig)

    monkeypatch.setattr(AstroFrame, 'read_grid', forbidden)
    p = PlotAstroData(fitsimage=path, v=np.array([42.]))
    try:
        np.testing.assert_array_equal(p.v, [42.])
    finally:
        for fig in p.figs:
            plt.close(fig)


def test_grid_header_shape_and_restfreq(tmp_path):
    with pytest.raises(ValueError, match='fitsimage'):
        AstroFrame().read_grid()
    path = EXAMPLES / 'test3D.fits'
    f = AstroFrame(fitsimage=path, vsys=2.)
    h = fits.getheader(path)
    freq = h['CRVAL3'] + (np.arange(h['NAXIS3']) + 1 - h['CRPIX3']) * h['CDELT3']
    np.testing.assert_array_equal(f.read_grid(restfreq=0)[2], np.sort(freq))
    invalid = tmp_path / 'invalid.fits'
    fits.writeto(invalid, np.zeros((2, 3, 4, 5)), h)
    with pytest.raises(ValueError, match='must be 2D or 3D'):
        AstroFrame(fitsimage=invalid).read_grid()
