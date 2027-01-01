"""Regression for the major-axis angle of a deprojected beam."""
from pathlib import Path
import unittest
import numpy as np
from plotastrodata.analysis_utils import AstroData, AstroFrame

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "example_data" / "test2D.fits"

def rotation(pa):
    p = np.deg2rad(pa)
    return np.array([[np.cos(p), -np.sin(p)], [np.sin(p), np.cos(p)]])

def beam_shape(beam):
    major, minor, pa = beam
    r = rotation(pa)
    return r @ np.diag([major**2, minor**2]) @ r.T

def expected_shape(beam, pa, incl):
    # A maps output coordinates to input coordinates. Pulling back the
    # Gaussian transforms the second-moment matrix by A^-1 S A^-T.
    r = rotation(pa)
    expansion = r @ np.diag([1., 1. / np.cos(np.deg2rad(incl))]) @ r.T
    return expansion @ beam_shape(beam) @ expansion.T

def angular_error(a, b):
    return abs((a - b + 90.) % 180. - 90.)

class DeprojectBeamTests(unittest.TestCase):
    def load_image(self, fixture=FIXTURE):
        data = AstroData(fitsimage=fixture, sigma=.001)
        AstroFrame().read(data)
        return data

    def test_original_fits_identity_retains_major_axis(self):
        # The five non-PV FITS files have two spatial axes. testPV.fits
        # contains a position-velocity diagram, not a sky-plane image.
        for fixture in sorted((ROOT / "example_data").glob("test*.fits")):
            if fixture.name == "testPV.fits":
                continue
            with self.subTest(fixture=fixture.name):
                data = self.load_image(fixture)
                original = data.beam.copy()
                self.assertGreater(original[0], original[1])
                data.deproject(pa=0., incl=0.)
                self.assertLess(angular_error(data.beam[2], original[2]), 1e-6)
                np.testing.assert_allclose(data.beam[:2], original[:2], rtol=1e-13)

    def test_original_fits_nonzero_inclination_control(self):
        data = self.load_image()
        original = data.beam.copy()
        data.deproject(pa=30., incl=60.)
        np.testing.assert_allclose(beam_shape(data.beam), expected_shape(original, 30., 60.),
                                   rtol=1e-12, atol=1e-14)

    def test_axis_aligned_elliptical_beam(self):
        data = self.load_image()
        original = np.array([.30, .10, 0.])
        data.beam = original.copy()
        data.deproject(pa=0., incl=20.)
        np.testing.assert_allclose(beam_shape(data.beam), expected_shape(original, 0., 20.),
                                   rtol=1e-12, atol=1e-14)

    def test_exact_circle_has_finite_angle_and_correct_axes(self):
        data = self.load_image()
        original = np.array([.20, .20, 0.])
        data.beam = original.copy()
        data.deproject(pa=0., incl=0.)
        self.assertTrue(np.isfinite(data.beam).all())
        np.testing.assert_allclose(beam_shape(data.beam), expected_shape(original, 0., 0.),
                                   rtol=1e-12, atol=1e-14)

    def test_general_elliptical_transform_control(self):
        data = self.load_image()
        original = np.array([.30, .10, 26.])
        data.beam = original.copy()
        data.deproject(pa=-40., incl=52.)
        np.testing.assert_allclose(beam_shape(data.beam), expected_shape(original, -40., 52.),
                                   rtol=1e-12, atol=1e-14)

if __name__ == "__main__":
    unittest.main()
