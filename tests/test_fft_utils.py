"""Check the separate import paths for array FFTs, FITS sampling and plotting."""
import subprocess
import sys
from pathlib import Path

from plotastrodata.fft_utils import fftfits


def test_fft_imports():
    subprocess.run([sys.executable, '-c', """
import sys
import numpy as np
from plotastrodata.fft_utils import FftCentering, fftfits, fftfitssample

x = np.arange(7.)
transform = FftCentering(x, rfft=True)
np.testing.assert_allclose(transform.ifft(transform.fft(x)), x, atol=1e-12)
unexpected = {'astropy', 'matplotlib', 'plotastrodata.fits_utils',
              'plotastrodata.other_utils'} & sys.modules.keys()
assert not unexpected, unexpected

path = 'example_data/test2D.fits'
spectrum, u, v = fftfits(path)
sample = fftfitssample(path, index_u=1, index_v=2)
assert sample == spectrum[2, 1]
assert 'matplotlib.pyplot' not in sys.modules
"""], cwd=Path(__file__).resolve().parents[1], check=True)


def test_fft_figure(tmp_path):
    import matplotlib.pyplot as plt

    figures = plt.get_fignums()
    output = tmp_path / 'fft.png'
    fftfits(Path(__file__).resolve().parents[1] / 'example_data/test2D.fits',
            savefig=str(output))
    assert output.stat().st_size > 0
    assert plt.get_fignums() == figures
