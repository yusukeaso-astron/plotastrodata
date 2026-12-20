"""Regression checks for deferred dependencies in other_utils."""
import subprocess
import sys
from pathlib import Path
from typing import get_args, get_type_hints

import numpy as np

from plotastrodata import other_utils as utils


def test_grid_imports():
    subprocess.run([sys.executable, '-c', """
import sys
import numpy as np
from plotastrodata.other_utils import nearest_index, to4dim, trim

data = np.arange(6).reshape(2, 3)
assert to4dim(data).shape == (1, 1, 2, 3)
assert nearest_index(np.arange(3), 1) == 1
assert trim(data, x=np.arange(3), xlim=[1, 2])[0].shape == (2, 2)
unexpected = {'matplotlib', 'scipy'} & sys.modules.keys()
assert not unexpected, unexpected
"""], cwd=Path(__file__).resolve().parents[1], check=True)


def test_interpolation():
    from scipy.interpolate import RegularGridInterpolator

    axis = np.arange(2)
    cube = np.arange(8.).reshape(2, 2, 2)
    for func, axes, data in ((utils.RGIxy, (axis, axis), cube[0]),
                             (utils.RGIxyv, (axis, axis, axis), cube)):
        assert RegularGridInterpolator in get_args(get_type_hints(func)['return'])
        assert isinstance(func(*axes, data), RegularGridInterpolator)
        coords = np.meshgrid(*axes, indexing='ij')
        np.testing.assert_array_equal(func(*axes, data, coords), data, strict=True)


def test_emission_bounds():
    data = np.zeros((5, 6))
    data[1:3, 2:5] = 6
    assert utils._find_emission_bounds(data, 1, 2) == (slice(1, 3), slice(2, 5))


def test_close_figure(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    assert get_type_hints(utils.close_figure)['fig'] is Figure
    fig = plt.figure()
    output = tmp_path / 'figure.png'
    utils.close_figure(fig, savefig=output)
    assert output.stat().st_size > 0
    assert not plt.fignum_exists(fig.number)
