"""Regression tests for nearest-coordinate selection on integer axes."""

import numpy as np
import pytest

from plotastrodata.grid_utils import nearest_index, trim


def _exact_index(axis, target):
    """Reference distance and first-in-storage-order tie semantics."""
    return min(range(len(axis)),
               key=lambda i: abs(int(axis[i]) - int(target)))


@pytest.mark.parametrize('descending', [False, True])
@pytest.mark.parametrize('target', [12, np.uint8(12), np.int64(12)])
def test_nearest_index_unsigned_channels(descending, target):
    axis = np.array([0, 10, 20, 30], dtype=np.uint8)
    if descending:
        axis = axis[::-1]
    index = nearest_index(axis, target)
    assert type(index) is int
    assert index == _exact_index(axis, target)
    assert axis[index] == 10


@pytest.mark.parametrize('descending', [False, True])
def test_trim_preserves_nearest_integer_columns(descending):
    axis = np.array([0, 10, 20, 30], dtype=np.uint8)
    signal = np.array([[10, 11, 12, 13], [20, 21, 22, 23]])
    cols = np.array([1, 2, 3])
    if descending:
        axis = axis[::-1]
        signal = signal[:, ::-1]
        cols = np.array([0, 1, 2])
    limits = [np.uint8(12), np.uint8(27)]
    result, (x, y, v) = trim(data=signal, x=axis, xlim=limits)
    np.testing.assert_array_equal(x, axis[cols])
    np.testing.assert_array_equal(result, signal[:, cols])
    assert y is None and v is None


@pytest.mark.parametrize(('values', 'dtype', 'target'), [
    ([10, 20], np.uint8, np.uint8(15)),
    ([20, 10], np.uint8, np.uint8(15)),
    ([-128, -100, 0, 100], np.int8, np.int8(120)),
    ([2**53, 2**53 + 1, 2**53 + 2], np.uint64, np.int64(2**53 + 1)),
    ([0, 10, 20, 30], np.uint8, np.uint8(20)),
    ([0, 10, 20, 30], np.uint8, np.int64(-1)),
    ([0, 10, 20, 30], np.uint8, np.int64(35)),
    ([-10, 0, 10], np.int16, np.int16(-5)),
])
def test_nearest_index_exact_integer_distance(values, dtype, target):
    axis = np.array(values, dtype=dtype)
    assert nearest_index(axis, target) == _exact_index(axis, target)


def test_nearest_index_fraction_and_extended_precision():
    assert nearest_index(np.array([0, 10, 20], dtype=np.int16), 5.25) == 1
    assert nearest_index(np.array([0.0, 10.0, 20.0]), 4.75) == 0
    eps = np.finfo(np.longdouble).eps
    axis = np.longdouble(1) + eps * np.arange(3)
    assert nearest_index(axis, np.longdouble(1) + eps) == 1
