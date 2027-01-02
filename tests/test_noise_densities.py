"""Check intensity-noise densities against an independent radial integral."""

import math
from statistics import NormalDist

import numpy as np
import pytest

from plotastrodata.noise_utils import gauss, gauss_pbcor


INTENSITIES = np.array([-2, -0.75, 0, 0.375, 1.5, 3])
GAUSSIAN_CASES = ((1, 0), (0.75, 0.5), (1.5, -0.5))
CASES = ((1, 0, 1), (0.75, 0.5, 1.25), (1.5, -0.5, 0.75))
TOLERANCE = 2e-12


def radial_density(x, sigma, mean, radius, order):
    # Uniform disk area makes t=(r/r_out)**2 uniform on [0, 1].
    nodes, weights = np.polynomial.legendre.leggauss(order)
    values = []
    for node, weight in zip(nodes, weights):
        t = (float(node) + 1) / 2
        b = math.exp(-math.log(2) * radius**2 * t)
        z = (b * x - mean) / sigma
        values.append(float(weight) * b * math.exp(-0.5 * z**2))
    return math.fsum(values) / (2 * sigma * math.sqrt(2 * math.pi))


@pytest.mark.parametrize('sigma,mean', GAUSSIAN_CASES)
def test_gauss_matches_normal_density(sigma, mean):
    normal = NormalDist(mu=mean, sigma=sigma)
    expected = [normal.pdf(float(x)) for x in INTENSITIES]
    actual = gauss(INTENSITIES, sigma, mean)
    assert isinstance(actual, np.ndarray)
    assert actual.shape == INTENSITIES.shape
    np.testing.assert_allclose(actual, expected, atol=TOLERANCE,
                               rtol=TOLERANCE)

    scalar = gauss(0.0, sigma, mean)
    zero_dimensional = gauss(np.array(0.0), sigma, mean)
    assert type(scalar) is float
    assert isinstance(zero_dimensional, np.ndarray)
    assert zero_dimensional.shape == ()
    assert scalar == pytest.approx(normal.pdf(0), rel=TOLERANCE,
                                   abs=TOLERANCE)
    assert zero_dimensional.item() == pytest.approx(
        normal.pdf(0), rel=TOLERANCE, abs=TOLERANCE
    )


@pytest.mark.parametrize('sigma,mean,radius', CASES)
def test_gauss_pbcor_matches_equal_area_integral(sigma, mean, radius):
    low = [radial_density(float(x), sigma, mean, radius, 32)
           for x in INTENSITIES]
    high = [radial_density(float(x), sigma, mean, radius, 64)
            for x in INTENSITIES]
    np.testing.assert_allclose(low, high, atol=TOLERANCE, rtol=0)
    actual = gauss_pbcor(INTENSITIES, sigma, mean, radius)
    assert isinstance(actual, np.ndarray)
    assert actual.shape == INTENSITIES.shape
    np.testing.assert_allclose(actual, high, atol=TOLERANCE, rtol=TOLERANCE)


@pytest.mark.parametrize('sigma,mean,radius', CASES)
def test_gauss_pbcor_exact_zero_limit(sigma, mean, radius):
    a = math.log(2) * radius**2
    expected = NormalDist(mu=mean, sigma=sigma).pdf(0) * (-math.expm1(-a) / a)
    scalar = gauss_pbcor(0.0, sigma, mean, radius)
    zero_dimensional = gauss_pbcor(np.array(0.0), sigma, mean, radius)
    assert type(scalar) is float
    assert isinstance(zero_dimensional, np.ndarray)
    assert zero_dimensional.shape == ()
    assert scalar == pytest.approx(expected, rel=TOLERANCE, abs=TOLERANCE)
    assert zero_dimensional.item() == pytest.approx(
        expected, rel=TOLERANCE, abs=TOLERANCE
    )
