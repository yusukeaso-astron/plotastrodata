"""Exercise plotting imports in a fresh interpreter."""
import subprocess
import sys
from pathlib import Path


def test_array_map_imports():
    subprocess.run([sys.executable, '-c', """
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.ion()
from plotastrodata.plot_utils import PlotAstroData

assert not plt.isinteractive()
axis = np.arange(-2., 3.)
data = np.arange(25.).reshape(5, 5)
fig, ax = plt.subplots()
plot = PlotAstroData(rmax=2, fig=fig, ax=ax)
plot.add_color(data=data, x=axis, y=axis, sigma=1., vmin=0.)
fig.canvas.draw()
np.testing.assert_array_equal(ax.collections[0].get_array().reshape(5, 5), data)
unexpected = {'plotastrodata.coord_utils', 'plotastrodata.fitting_utils',
              'astropy', 'scipy', 'plotly', 'skimage'} & sys.modules.keys()
assert not unexpected, unexpected
plt.close(fig)
"""], cwd=Path(__file__).resolve().parents[1], check=True)
