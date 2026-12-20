"""Check FITS reads in a fresh interpreter, independent of test collection."""
import subprocess
import sys
from pathlib import Path


def test_default_fits_read_imports():
    subprocess.run([sys.executable, '-c', """
import sys
from plotastrodata.fits_utils import fits2data

data, (x, y, v), beam, unit, rms = fits2data('example_data/test2D.fits')
assert data.shape == (len(y), len(x))
assert rms is None
unexpected = {'matplotlib.pyplot', 'plotastrodata.fitting_utils',
              'plotastrodata.noise_utils'} & sys.modules.keys()
assert not unexpected, unexpected
"""], cwd=Path(__file__).resolve().parents[1], check=True)
