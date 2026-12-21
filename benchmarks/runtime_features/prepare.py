"""Create disposable source variants; do not modify the installed package."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--destination', type=Path)
args = parser.parse_args()
base = args.destination or Path(tempfile.mkdtemp(prefix='plotastro-features-', dir='/private/tmp'))
base.mkdir(exist_ok=True, parents=True)
original = (ROOT / 'plotastrodata/fft_utils.py').read_text()
imports = """__lazy_modules__ = ('plotastrodata.fits_utils', 'plotastrodata.other_utils')
if _sys.version_info >= (3, 15):
    from plotastrodata.fits_utils import fits2data
    from plotastrodata.other_utils import close_figure

"""
# Keep pre-3.15 function-local imports, since __lazy_modules__ is ignored there.
native = original.replace('from collections.abc import Callable\n',
                          'from collections.abc import Callable\nimport sys as _sys\n')
native = native.replace('\n__getattr__ =', '\n' + imports + '__getattr__ =')
native = native.replace('    from plotastrodata.fits_utils import fits2data\n\n    f,',
                        '    if _sys.version_info >= (3, 15):\n        _read_fits = fits2data\n    else:\n        from plotastrodata.fits_utils import fits2data as _read_fits\n\n    f,')
native = native.replace('= fits2data(fitsimage,', '= _read_fits(fitsimage,')
native = native.replace('        from plotastrodata.other_utils import close_figure\n\n        fig,',
                        '        if _sys.version_info >= (3, 15):\n            _close_figure = close_figure\n        else:\n            from plotastrodata.other_utils import close_figure as _close_figure\n\n        fig,')
native = native.replace('        close_figure(fig, savefig, show)',
                        '        _close_figure(fig, savefig, show)')
naive = original.replace('\n__getattr__ =',
                         '\n' + imports.replace('if _sys.version_info >= (3, 15):\n', '').replace('    from ', 'from ') + '__getattr__ =')
naive = naive.replace('    from plotastrodata.fits_utils import fits2data\n\n', '')
naive = naive.replace('        from plotastrodata.other_utils import close_figure\n\n', '')
for variant in ['baseline', 'native', 'native_unconditional', 'typing312', 'typing312_fixed']:
    target = base / variant
    target.mkdir()
    for directory in ['plotastrodata', 'tests']:
        shutil.copytree(ROOT / directory, target / directory,
                        ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT / 'example_data', target / 'example_data',
                    ignore=shutil.ignore_patterns('output', 'output_expected'))
    if variant.startswith('native'):
        (target / 'plotastrodata/fft_utils.py').write_text(native if variant == 'native' else naive)
    if variant.startswith('typing312'):
        # Convert the shared aliases, including validators, to real PEP 695 aliases.
        names = {
            '_input_types.py': ['IntegerScalar', 'FloatInput', 'PathInput', 'RealScalar'],
            '_type_utils.py': ['FloatScalar', 'GaussianShape', 'RealSequence', 'PositionPair',
                               'Position', 'Positions', 'BeamInput', '_FloatNormalizationInput',
                               '_FloatNormalizationResult'],
            '_validated_types.py': ['ValidatedFloat', 'ValidatedBeamTriple', 'ValidatedBeams'],
        }
        for filename, aliases in names.items():
            path = target / 'plotastrodata' / filename
            source = path.read_text()
            for alias in aliases:
                source, count = re.subn(rf'^{alias} = ', f'type {alias} = ', source, flags=re.M)
                assert count == 1, alias
            path.write_text(source)
    if variant == 'typing312_fixed':
        path = target / 'plotastrodata/pngpdf_utils.py'
        source = path.read_text().replace('from PIL import Image',
                                          'import numpy as np\n\nfrom PIL import Image')
        source = source.replace('isinstance(row, RealScalar)',
                                'isinstance(row, (int, float, np.integer, np.floating))')
        source = source.replace('isinstance(v, RealScalar)',
                                'isinstance(v, (int, float, np.integer, np.floating))')
        path.write_text(source)
    patch = []
    for path in sorted((target / 'plotastrodata').glob('*.py')):
        old = (ROOT / 'plotastrodata' / path.name).read_text()
        new = path.read_text()
        patch.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                          fromfile='a/plotastrodata/'+path.name,
                                          tofile='b/plotastrodata/'+path.name))
    if patch:
        (Path(__file__).parent / f'{variant}.patch').write_text(''.join(patch))
metadata = {'workspace': str(ROOT), 'copies': str(base), 'source_sha256': {
    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted((ROOT / 'plotastrodata').glob('*.py'))}}
(base / 'snapshot.json').write_text(json.dumps(metadata, indent=2)+'\n')
print(base)
