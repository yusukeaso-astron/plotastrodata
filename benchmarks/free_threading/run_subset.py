"""Run dependency-available regressions and record the GIL state afterward."""
import argparse
import json
import os
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument('source', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output = args.output.resolve()
args.source = args.source.resolve()
if args.output.exists():
    parser.error('Choose an unused output file')
os.chdir(args.source)
sys.path.insert(0, str(args.source))
import pytest  # noqa: E402

before = getattr(sys, '_is_gil_enabled', lambda: True)()
tests = ['tests/test_velocity_centering.py', 'tests/test_numerical_utils.py',
         'tests/test_noise_utils.py', 'tests/test_other_utils.py',
         'tests/test_type_utils.py', 'tests/test_plot_utils.py',
         'tests/test_pngpdf_utils.py', 'tests/test_fitting_utils.py',
         'tests/test_analysis_utils.py::test_array_analysis_imports',
         'tests/test_analysis_utils.py::test_interpolation_and_convolution']
deselected = [
    'tests/test_numerical_utils.py::test_scalar_and_array_outputs[BnuT]',
    'tests/test_numerical_utils.py::test_scalar_and_array_outputs[JnuT]',
]
# Both require Astropy constants, unavailable in the wheel-only environment.
options = [item for test in deselected for item in ['--deselect', test]]
code = pytest.main(['-q', *tests, *options])
after = getattr(sys, '_is_gil_enabled', lambda: True)()
args.output.write_text(json.dumps(dict(returncode=int(code), gil_before=before,
                                       gil_after=after, selected=tests, deselected=deselected), indent=2)+'\n')
assert before == after, 'Regression imports changed GIL state'
raise SystemExit(code)
