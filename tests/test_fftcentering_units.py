"""Unit-invariant recovery of the sample count from real FFT grids."""

import numpy as np
import pytest

from plotastrodata.fft_utils import (
    fftcentering,
    fftcentering2,
    ifftcentering,
    ifftcentering2,
)


def direct_dft(data, x, u, y=None, v=None):
    """Finite exponential sum at the physical frequencies, without FFTs."""
    x_phase = np.exp(-2j * np.pi * u[:, None] * x[None, :])
    if y is None:
        return x_phase @ data
    y_phase = np.exp(-2j * np.pi * v[:, None] * y[None, :])
    return y_phase @ data @ x_phase.T


@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize(
    "nx, dx, rfft, explicit",
    [
        pytest.param(7, 1.0, True, False, id="odd"),
        pytest.param(7, 1e9, True, False, id="odd-rescaled"),
        pytest.param(7, -1e9, True, False, id="odd-negative-spacing"),
        pytest.param(7, 1e9, True, True, id="explicit-odd"),
        pytest.param(6, 1.0, True, False, id="even"),
        pytest.param(6, 1e9, True, False, id="even-rescaled"),
        pytest.param(7, 1e9, False, False, id="full-complex"),
    ],
)
def test_centered_fft_roundtrip(nx, dx, rfft, explicit, ndim):
    data = np.array([2, -1, 3, 0, 5, 4, -2])[:nx]
    if not rfft:
        data = data + 1j * np.arange(nx)
    x = dx * np.arange(nx)
    inverse_kw = {"nx": nx} if explicit else {}

    if ndim == 1:
        spectrum, u = fftcentering(data, x, rfft=rfft)
        np.testing.assert_allclose(
            spectrum, direct_dft(data, x, u), rtol=0, atol=1e-10
        )
        recovered, actual_x = ifftcentering(
            spectrum, u, x0=0, dx=dx, rfft=rfft, **inverse_kw
        )
    else:
        y = np.arange(3)
        data = (y[:, None] + 1) * data + y[:, None]
        spectrum, u, v = fftcentering2(data, x, y, rfft=rfft)
        np.testing.assert_allclose(
            spectrum, direct_dft(data, x, u, y, v), rtol=0, atol=1e-10
        )
        recovered, actual_x, actual_y = ifftcentering2(
            spectrum, u, v, x0=0, y0=0, dx=dx, rfft=rfft, **inverse_kw
        )
        np.testing.assert_allclose(actual_y, y, rtol=1e-12, atol=1e-12)

    assert recovered.shape == data.shape
    np.testing.assert_allclose(actual_x / dx, np.arange(nx),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(recovered, data, rtol=1e-12, atol=1e-12)


def test_unspecified_grid_retains_even_default():
    original = np.array([2, -1, 3, 0, 5, 4])
    spectrum, _ = fftcentering(original, rfft=True)
    recovered, x = ifftcentering(spectrum, x0=0, rfft=True)
    assert recovered.shape == original.shape
    np.testing.assert_allclose(recovered, original, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(x, np.arange(original.size),
                               rtol=1e-12, atol=1e-12)
