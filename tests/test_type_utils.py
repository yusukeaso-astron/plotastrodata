"""Check deferred validation, precision, and public output boundaries."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from plotastrodata._type_utils import _normalize_float


def test_validation_imports():
    subprocess.run([sys.executable, '-c', """
import sys
from plotastrodata import _type_utils as types
from plotastrodata import fft_utils, fitting_utils, noise_utils, other_utils, script_utils

assert 'pydantic' not in sys.modules
from plotastrodata._type_utils import ValidatedFloat, ValidatedBeamTriple, ValidatedBeams
assert 'pydantic' in sys.modules
assert types.ValidatedFloat is ValidatedFloat
assert types.ValidatedBeamTriple is ValidatedBeamTriple
assert types.ValidatedBeams is ValidatedBeams
"""], cwd=Path(__file__).resolve().parents[1], check=True)


def test_normalization_boundaries():
    assert type(_normalize_float(np.float32(1))) is float
    assert type(_normalize_float(np.int64(1), force_float=True)) is float
    precise = np.longdouble('1.000000000000000001')
    assert _normalize_float(precise, force_float=True) is precise
    for dtype in (np.float32, np.int64, np.longdouble):
        for data in (np.array(1, dtype=dtype), np.ones(3, dtype=dtype)):
            assert _normalize_float(data, force_float=True) is data
    assert type(_normalize_float(np.array(1.), array_output=False)) is float


def test_validated_configurations():
    from pydantic import ValidationError

    from plotastrodata.analysis_utils import AstroFrame
    from plotastrodata.plot_utils import Beam

    precise = np.longdouble('1.000000000000000001')
    frame = AstroFrame(rmax=precise, dist='2.5')
    assert isinstance(frame.rmax, np.longdouble) and frame.rmax == precise
    assert type(frame.dist) is float and frame.dist == 2.5
    beam = Beam(beam=[[precise, 1, 45], [None, None, None]])
    assert isinstance(beam.beam[0][0], np.longdouble)
    assert beam.beam[0][0] == precise
    with pytest.raises(ValidationError):
        Beam(beam=[1, None, 45])
