"""Regression checks for noise estimates and their deferred imports."""
import subprocess
import sys
from pathlib import Path

import numpy as np

from plotastrodata.noise_utils import estimate_rms, gauss_pbcor


def test_basic_noise_imports():
    subprocess.run([sys.executable, '-c', """
import sys
import numpy as np
from plotastrodata.noise_utils import Noise, estimate_rms, gauss

data = np.linspace(-2, 2, 101)
for method in ('std', 'med', 'iter', 'neg'):
    assert estimate_rms(data, method) > 0
Noise(data, 'hist').gen_histogram()
assert gauss(0., 1., 0.) > 0
unexpected = {'scipy', 'matplotlib', 'plotastrodata.fitting_utils'} & sys.modules.keys()
assert not unexpected, unexpected
"""], cwd=Path(__file__).resolve().parents[1], check=True)


def test_median_scale():
    from scipy.special import ndtri

    for dtype in (np.float32, np.float64, np.longdouble):
        data = np.array([-3, -1, 1, 3], dtype=dtype)
        rms = estimate_rms(data, 'med')
        assert type(rms) is (np.longdouble if dtype is np.longdouble else float)
        np.testing.assert_allclose(rms, np.sqrt(5) / ndtri(0.75), rtol=1e-14)


def test_primary_beam_density():
    density = gauss_pbcor(np.array([-1., 0., 1.]), 1., 0., 1.)
    assert np.all(np.isfinite(density))
    assert density[0] == density[2]
    assert density[1] > density[0] > 0
