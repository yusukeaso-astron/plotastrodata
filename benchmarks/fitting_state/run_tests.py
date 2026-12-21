"""Run MCMC regression checks from a spawn-safe main entry point."""
import argparse
import json
import os
from pathlib import Path
import sys
import sysconfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--available-only', action='store_true',
                        help='Exclude features requiring unavailable Astropy')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error('Choose an unused output path')
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    sys.path.insert(0, str(root))
    import pytest

    gil = getattr(sys, '_is_gil_enabled', lambda: True)
    before = gil()
    if args.available_only:
        tests = ['tests/test_batch_fitting.py', 'tests/test_fitting_concurrency.py', 'tests/test_velocity_centering.py',
                 'tests/test_numerical_utils.py', 'tests/test_noise_utils.py',
                 'tests/test_other_utils.py', 'tests/test_type_utils.py',
                 'tests/test_plot_utils.py', 'tests/test_pngpdf_utils.py',
                 'tests/test_fitting_utils.py',
                 'tests/test_analysis_utils.py::test_array_analysis_imports',
                 'tests/test_analysis_utils.py::test_interpolation_and_convolution']
        excluded = ['tests/test_numerical_utils.py::test_scalar_and_array_outputs[BnuT]',
                    'tests/test_numerical_utils.py::test_scalar_and_array_outputs[JnuT]']
    else:
        tests, excluded = ['tests'], []
    options = [item for test in excluded for item in ['--deselect', test]]
    result = pytest.main(['-q', *tests, *options])
    record = dict(python=sys.version, returncode=int(result), selected=tests,
                  deselected=excluded, gil_before=before, gil_after=gil(),
                  free_threaded_build=bool(sysconfig.get_config_var('Py_GIL_DISABLED')))
    args.output.write_text(json.dumps(record, indent=2)+'\n')
    if record['free_threaded_build']:
        assert not before and not gil(), 'Free-threaded tests must keep the GIL disabled'
    raise SystemExit(result)


if __name__ == '__main__':
    main()
