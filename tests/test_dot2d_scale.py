"""Native dot2d arithmetic regression fixtures; no FITS or model data."""
import numpy as np
from plotastrodata.matrix_utils import dot2d


def test_dot2d_exact_binary_fraction_planes():
    i = np.arange(256)[None, :]
    j = np.arange(256)[:, None]
    x = ((5*i + 3*j) % 43 - 21).astype(float) / 4
    y = ((7*i + 2*j) % 31 - 15).astype(float) / 8
    m = np.array([[0.75, -1.25], [-0.5, 0.375]])
    want = np.empty((2, *x.shape), dtype=float)
    for row in range(x.shape[0]):
        for col in range(x.shape[1]):
            u, v = float(x[row,col]), float(y[row,col])
            want[:, row, col] = [0.75*u - 1.25*v, -0.5*u + 0.375*v]
    for inputs in ((x,y), [x,y], np.stack((x,y))):
        result = dot2d(m, inputs)
        np.testing.assert_array_equal(result, want)
        assert not any(np.shares_memory(result, a) for a in inputs)


def test_dot2d_preserves_negative_zero_and_input():
    x = np.full((256,256), -0.)
    y = np.full((256,256), 0.)
    m = np.array([[1.,-1.],[-1.,1.]])
    out = dot2d(m,(x,y))
    assert np.all(out == 0)
    assert np.signbit(out[0]).all() and not np.signbit(out[1]).any()
    assert np.all(x == 0) and np.signbit(x).all()
    assert np.all(y == 0) and not np.signbit(y).any()


def test_dot2d_small_broadcast_fallback():
    xx = np.arange(3)[None,:]
    yy = np.arange(2)[:,None]
    m = [[2,-1],[3,4]]
    out = dot2d(m,(xx,yy))
    want = [[[0,2,4],[-1,1,3]],[[0,3,6],[4,7,10]]]
    np.testing.assert_array_equal(out, want)
    assert out.dtype == np.result_type(xx.dtype, yy.dtype)
