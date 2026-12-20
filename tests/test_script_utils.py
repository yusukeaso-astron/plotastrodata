"""Check import boundaries and script generation for images and cubes."""
import subprocess
import sys
from pathlib import Path

import pytest

from plotastrodata.script_utils import generate_cube_script, generate_image_script

ROOT = Path(__file__).resolve().parents[1]


def test_generator_imports():
    subprocess.run([sys.executable, '-c', """
import sys
from plotastrodata.script_utils import generate_cube_script

assert 'astropy' not in sys.modules
try:
    generate_cube_script('example_data/test2D.fits')
except ValueError as exc:
    assert '3D RA/Dec' in str(exc)
else:
    raise AssertionError('A 2D image was accepted as a cube')
unexpected = {'plotastrodata.analysis_utils', 'plotastrodata.noise_utils',
              'plotastrodata.plot_utils'} & sys.modules.keys()
assert not unexpected, unexpected
"""], cwd=ROOT, check=True)


@pytest.mark.parametrize(('generate', 'filename', 'method'), [
    (generate_image_script, 'test2D.fits', 'hist-pbcor'),
    (generate_cube_script, 'test3D.fits', 'edge,hist-pbcor'),
])
def test_generate_script(generate, filename, method, tmp_path, monkeypatch):
    from plotastrodata.analysis_utils import AstroData

    def limits(data, *, pbcor):
        assert pbcor and data.sigma is None
        return (2., None, None) if data.data.ndim == 2 else (2., -1., 1.)

    monkeypatch.setattr(AstroData, 'estimate_ranges', limits)
    output = tmp_path / 'plot.py'
    path = ROOT / 'example_data' / filename
    assert generate(path, output) == output
    source = output.read_text()
    assert repr(str(path)) in source
    assert f'sigma={method!r}' in source
    assert 'from plotastrodata.analysis_utils import AstroData, AstroFrame' in source
    with pytest.raises(FileExistsError):
        generate(path, output)
