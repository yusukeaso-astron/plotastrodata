"""Independent and order-invariant FITS header, image and beam reads."""
import gc
from itertools import permutations
import weakref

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


@pytest.fixture
def opened_files(monkeypatch):
    handles = []
    original_open = fits.open

    def track_open(*args, **kwargs):
        hdus = original_open(*args, **kwargs)
        handles.append(hdus.fileinfo(0)['file'])
        return hdus

    monkeypatch.setattr(fits, 'open', track_open)
    return handles


@pytest.mark.parametrize('order', list(permutations(('header', 'data', 'beam'))))
@pytest.mark.parametrize('table', [True, False])
def test_getter_order(order, table, request):
    path = request.getfixturevalue('with_beams' if table else 'image')
    opened_files = request.getfixturevalue('opened_files')
    fd = FitsData(path)
    with fd as reader:
        assert reader is fd
        assert not opened_files
        values = {key: getattr(fd, 'get_' + key)() for key in order}
        assert values['header'] is fd.hdu.header
        assert len(opened_files) == 1
        assert not opened_files[0].closed
    assert opened_files[0].closed
    np.testing.assert_array_equal(values['data'], np.arange(6).reshape(2, 3))
    expected = [3., 1., 20.] if table else [5., 4., 45.]
    np.testing.assert_allclose(values['beam'], expected)


def test_close_and_reopen(image, opened_files):
    fd = FitsData(image)
    fd.close()
    with fd:
        pass
    assert not opened_files
    header = fd.get_header()
    header['BUNIT'] = 'Jy'
    data = fd.get_data()
    fd.close()
    fd.close()
    assert opened_files[0].closed
    assert fd.get_header() is header
    assert len(opened_files) == 1
    with fd:
        np.testing.assert_array_equal(fd.get_data(), data)
        assert fd.hdu.header is header
    assert len(opened_files) == 2
    assert opened_files[1].closed


def test_exception_closes_file(image, opened_files):
    with pytest.raises(RuntimeError, match='during read'):
        with FitsData(image) as fd:
            fd.get_header()
            raise RuntimeError('during read')
    assert opened_files[0].closed


def test_plain_instance_cleanup(image, opened_files):
    fd = FitsData(image)
    pixels = fd.get_data()
    ref = weakref.ref(fd)
    del fd
    gc.collect()
    assert ref() is None
    assert opened_files[0].closed
    np.testing.assert_array_equal(pixels, np.arange(6).reshape(2, 3))
