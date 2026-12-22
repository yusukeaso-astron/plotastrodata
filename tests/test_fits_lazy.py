"""Independent and order-invariant FITS header, image and beam reads."""
from itertools import permutations

import numpy as np
import pytest
from astropy.io import fits

from plotastrodata.fits_utils import FitsData


@pytest.fixture
def image(tmp_path):
    path = tmp_path / 'image.fits'
    hdu = fits.PrimaryHDU(np.arange(6, dtype=np.int16).reshape(2, 3))
    hdu.header.update(BMAJ=5 / 3600, BMIN=4 / 3600, BPA=45.,
                      CTYPE1='RA---SIN', CTYPE2='DEC--SIN',
                      CRVAL1=15., CRVAL2=30., CUNIT1='deg', CUNIT2='deg')
    hdu.writeto(path)
    return path


@pytest.fixture
def with_beams(image):
    columns = [fits.Column(name=key, format='E', array=values)
               for key, values in [('BMAJ', [2., 5., 3.]),
                                   ('BMIN', [1., 2., 1.]),
                                   ('BPA', [0., 10., 20.])]]
    with fits.open(image, mode='append') as hdus:
        hdus.append(fits.BinTableHDU.from_columns(columns, name='BEAMS'))
    return image


def forbidden(*args, **kwargs):
    pytest.fail('Accessed an unrelated FITS payload')


def test_header_and_center_only(with_beams, monkeypatch):
    monkeypatch.setattr(fits.PrimaryHDU, 'data', property(forbidden))
    monkeypatch.setattr(fits.BinTableHDU, 'data', property(forbidden))
    fd = FitsData(with_beams)
    assert fd.get_center() is not None
    assert fd.get_header('CRVAL1') == 15.
    assert not hasattr(fd, 'hdu')


def test_image_without_beam_table(with_beams, monkeypatch):
    monkeypatch.setattr(fits.BinTableHDU, 'data', property(forbidden))
    fd = FitsData(with_beams)
    header = fd.get_header()
    header['BUNIT'] = 'Jy'
    pixels = fd.get_data()
    assert fd.hdu.header is header
    assert fd.hdu.header['BUNIT'] == 'Jy'
    assert fd.get_data() is pixels
    np.testing.assert_array_equal(pixels, np.arange(6).reshape(2, 3))


def test_beam_without_image(with_beams, monkeypatch):
    monkeypatch.setattr(fits.PrimaryHDU, 'data', property(forbidden))
    fd = FitsData(with_beams)
    np.testing.assert_allclose(fd.get_beam(dist=2.), [6., 2., 20.])
    monkeypatch.setattr(fits, 'open', forbidden)
    fd.gen_beam(dist=3.)
    np.testing.assert_allclose(fd.get_beam(), [9., 3., 20.])


@pytest.mark.parametrize('order', list(permutations(('header', 'data', 'beam'))))
@pytest.mark.parametrize('table', [True, False])
def test_getter_order(order, table, request):
    fd = FitsData(request.getfixturevalue('with_beams' if table else 'image'))
    values = {key: getattr(fd, 'get_' + key)() for key in order}
    assert values['header'] is fd.hdu.header
    np.testing.assert_array_equal(values['data'], np.arange(6).reshape(2, 3))
    expected = [3., 1., 20.] if table else [5., 4., 45.]
    np.testing.assert_allclose(values['beam'], expected)
