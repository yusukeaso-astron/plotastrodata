"""Regression tests for analysis dependencies and runtime annotations."""
import subprocess
import sys
from pathlib import Path
from typing import get_args, get_type_hints

import numpy as np

from plotastrodata.analysis_utils import AstroData, AstroFrame, quadrantmean


def test_array_analysis_imports():
    subprocess.run([sys.executable, '-c', """
import sys
import numpy as np
from plotastrodata.analysis_utils import AstroData, AstroFrame

axis = np.arange(-2., 3.)
d = AstroData(data=np.full((5, 5, 5), 4.), x=axis, y=axis, v=axis,
              sigma=1., beam=[2., 2., 0.])
AstroFrame().read(d)
d.moment()
np.testing.assert_allclose(d.mom0, 20.)
d.circularbeam()
unexpected = {'astropy', 'scipy', 'matplotlib', 'plotastrodata.fitting_utils',
              'plotastrodata.fits_utils'} & sys.modules.keys()
assert not unexpected, unexpected
"""], cwd=Path(__file__).resolve().parents[1], check=True)


def test_interpolation_and_convolution():
    axis = np.arange(-2., 3.)
    cube = np.arange(125.).reshape(5, 5, 5)
    d = AstroData(data=cube.copy(), x=axis, y=axis, v=axis + 0.25,
                  sigma=1., beam=[2., 1., 0.])
    AstroFrame().read(d)
    d.centering(includexy=False, includev=True)
    np.testing.assert_allclose(d.data[1:], cube[1:] - 6.25)
    averaged, _, _ = quadrantmean(cube[0], axis, axis)
    np.testing.assert_allclose(averaged, 12.)
    d.circularbeam()
    np.testing.assert_array_equal(d.beam, [2., 2., 0.])
    assert d.data.shape == cube.shape
    assert np.isfinite(d.data[2]).all()


def test_fits_header_annotations():
    from astropy.io.fits import Header

    assert Header in get_args(get_type_hints(AstroData)['fitsheader'])
    assert Header in get_args(get_type_hints(AstroData.writetofits)['header'])
