"""Check fitting imports in a fresh interpreter, independent of test order."""
import subprocess
import sys
from pathlib import Path


def test_numerical_fitting_imports():
    subprocess.run([sys.executable, '-c', """
import sys
import numpy as np
from plotastrodata.fitting_utils import EmceeCorner, gaussian1d, gaussfit1d

x = np.linspace(-3., 3., 17)
y = gaussian1d(x, 1., 0., 2.)
assert y.shape == x.shape
fitter = EmceeCorner(bounds=[[-2., 2.], [-2., 2.]],
                     logl=lambda p: -0.5 * (p[0]**2 + p[1]**2))
fitter.posteriorongrid(ngrid=11)
unexpected = {'matplotlib.pyplot', 'matplotlib.figure', 'corner', 'emcee',
              'ptemcee', 'dynesty'} & sys.modules.keys()
assert not unexpected, unexpected

np.random.seed(12345)
result = gaussfit1d(x, y, sigma=0.1, nsteps=20, nburnin=5)
assert result['popt'].shape == (3,)
assert result['sigma'] == 0.1
assert 'matplotlib.pyplot' not in sys.modules
"""], cwd=Path(__file__).resolve().parents[1], check=True)
