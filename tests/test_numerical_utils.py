"""Regression tests for lightweight numerical modules."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from plotastrodata import _validation_utils as validation
from plotastrodata import ext_utils, los_utils, matrix_utils


def test_numerical_imports():
    subprocess.run([sys.executable, '-c', """
import sys
from plotastrodata import ext_utils, los_utils, matrix_utils, _validation_utils

unexpected = {'astropy', 'matplotlib', 'pydantic', 'scipy'} & sys.modules.keys()
assert not unexpected, unexpected
"""], cwd=Path(__file__).resolve().parents[1], check=True)


def test_cosine_taper():
    weights = ext_utils.costaper((np.int64(5), 6), npix=np.int32(2))
    expected = np.outer([0, .5, 1, .5, 0], [0, .5, 1, 1, .5, 0])
    np.testing.assert_allclose(weights, expected)
    with pytest.raises(ValueError):
        ext_utils.costaper((5,), npix=True)


def test_rotation_matrices():
    rotated = matrix_utils.dot2d(matrix_utils.Mrot(90), [1, 0])
    np.testing.assert_allclose(rotated, [0, 1], atol=1e-15)
    for axis in (1, 2, 3):
        matrix = matrix_utils.Mrot3d(37, axis)
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-15)


@pytest.mark.parametrize('polar', [False, True])
def test_coordinate_round_trip(polar):
    observed = np.array([[1., -2.], [3., 4.], [-5., 6.]])
    angles = {'pa': 25., 'incl': 60., 'phi0': 12., 'theta0': 75., 'polar': polar}
    system = los_utils.obs2sys(*observed, **angles)
    np.testing.assert_allclose(los_utils.sys2obs(*system, **angles), observed)


@pytest.mark.parametrize('function', [
    ext_utils.BnuT, ext_utils.JnuT,
    lambda value: los_utils.polarvel2losvel(value, 0., 0., 0., 0.),
])
def test_scalar_and_array_outputs(function):
    assert type(function(np.float32(30))) is float
    assert isinstance(function(np.longdouble(30)), np.longdouble)
    scalar_array = function(np.array(30.))
    assert isinstance(scalar_array, np.ndarray) and scalar_array.shape == ()


def test_scalar_validation():
    assert validation._is_positive_real_scalar(np.longdouble(1)) is True
    assert validation._is_finite_real_scalar(10**400) is True
    assert validation._is_uniform_spacing(np.array([1., 1.]), 1) is True
    for value in (True, np.bool_(True), np.array(1), np.inf, np.nan):
        assert validation._is_finite_real_scalar(value) is False
        with pytest.raises(ValueError):
            validation._require_integer(value, 'count')
