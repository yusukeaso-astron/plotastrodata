"""Check the interpolation prototype, independently of benchmark timing."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI

rng = np.random.default_rng(14)
cases = 0
for dtype in [np.float32, np.float64, np.complex64, np.complex128, np.int32]:
    for descending in [False, True]:
        v = np.linspace(-4., 4., 64) + .017
        if descending:
            v = v[::-1]
        a = rng.normal(size=(64, 7, 9)).astype(dtype)
        if np.dtype(dtype).kind == 'c':
            a += 1j * rng.normal(size=a.shape)
        if np.dtype(dtype).kind in 'fc':
            a[24, 2, 3] = np.nan
        new = v - v[np.argmin(abs(v))]
        outdtype = a.dtype if a.dtype.kind in 'fc' else np.dtype(float)
        expected = np.empty(a.shape, dtype=outdtype)
        for i in range(7):
            for j in range(9):
                expected[:, i, j] = RGI((v,), a[:, i, j], bounds_error=False,
                                        fill_value=np.nan)(new)
        actual = RGI((v,), a, bounds_error=False, fill_value=np.nan)(new).astype(outdtype)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0, equal_nan=True)
        assert actual.dtype == expected.dtype
        cases += 1
print(f'{cases} prototype comparisons passed (full arrays, dtype, NaNs, both axis orders)')
