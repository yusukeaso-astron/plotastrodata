"""Check scalar constants and when other modules load them."""
import subprocess
import sys
from pathlib import Path

import numpy as np

from plotastrodata import const_utils as cu


def test_constant_types():
    assert type(cu.atm) is int
    assert cu.c_kms == cu.c / 1000
    assert cu.au == cu.AU == cu.astronomical_unit
    for name, value in vars(cu).items():
        if not name.startswith('_') and isinstance(value, (int, float, np.number)):
            assert type(value) in (int, float, np.longdouble), name


def test_constants_on_demand():
    subprocess.run([sys.executable, '-c', """
import sys
from plotastrodata.ext_utils import BnuT, JnuT, costaper

costaper((8, 8))
assert 'astropy' not in sys.modules
from plotastrodata.fits_utils import fits2data
fits2data('example_data/test2D.fits')
assert 'plotastrodata.const_utils' not in sys.modules
_, (_, _, velocity), *_ = fits2data('example_data/test3D.fits')
assert velocity is not None
assert 'plotastrodata.const_utils' in sys.modules
assert BnuT() > 0 and JnuT() > 0
"""], cwd=Path(__file__).resolve().parents[1], check=True)
