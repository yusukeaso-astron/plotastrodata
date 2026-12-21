"""Compare chunked velocity centering with the historical per-pixel path."""
import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator as RGI

from plotastrodata.analysis_utils import AstroData
from plotastrodata.other_utils import nearest_index


@pytest.mark.parametrize('dtype', [
    np.int32, np.float32, np.float64, np.complex64, np.complex128, np.longdouble,
])
@pytest.mark.parametrize('descending', [False, True])
def test_velocity_centering_matches_pixel_loop(dtype, descending):
    rng = np.random.default_rng(42)
    v = np.linspace(-4., 4., 16) + .017
    if descending:
        v = v[::-1]
    values = rng.normal(size=(16, 6, 8)).astype(dtype)
    if np.dtype(dtype).kind == 'c':
        values += 1j * rng.normal(size=values.shape)
    if np.dtype(dtype).kind in 'fc':
        values[5, 2, 3] = np.nan
    # Noncontiguous input must not require a full flattened copy.
    values = values[:, ::2, ::-2]
    _compare(values, v)


def _compare(values, v):
    nv, ny, nx = values.shape
    dtype = values.dtype if values.dtype.kind in 'fc' else np.dtype(float)
    vnew = v - v[nearest_index(v)]
    expected = np.empty((nv, ny, nx), dtype=dtype)
    for i in range(ny):
        for j in range(nx):
            expected[:, i, j] = RGI(
                (v,), values[:, i, j], bounds_error=False,
                fill_value=np.nan)(vnew)
    d = AstroData(data=values, v=v.copy(), x=np.arange(nx), y=np.arange(ny))
    original = values.copy()
    # The velocity-only path historically ignores interpolation kwargs.
    d.centering(includexy=False, includev=True, method='nearest')
    np.testing.assert_array_equal(d.data, expected)
    np.testing.assert_array_equal(d.v, vnew)
    np.testing.assert_array_equal(d.x, np.arange(nx))
    np.testing.assert_array_equal(d.y, np.arange(ny))
    np.testing.assert_array_equal(values, original)
    assert d.data.dtype == expected.dtype


@pytest.mark.parametrize('shape', [(64, 3, 2051), (64, 17, 129)])
def test_velocity_centering_chunks_both_spatial_axes(shape, monkeypatch):
    import scipy.interpolate

    sizes = []

    def tracked(points, values, **kwargs):
        sizes.append(values.shape[1] * values.shape[2])
        return RGI(points, values, **kwargs)

    monkeypatch.setattr(scipy.interpolate, 'RegularGridInterpolator', tracked)
    values = np.random.default_rng(7).normal(size=shape)
    _compare(values, np.linspace(-4., 4., shape[0]) + .017)
    assert len(sizes) > 1
    assert max(sizes) <= 2048


@pytest.mark.parametrize('v', [np.array([.25]), np.array([-1., 0., 1.])])
def test_velocity_centering_single_channel_or_no_shift(v):
    _compare(np.arange(len(v) * 6.).reshape(len(v), 2, 3), v)
