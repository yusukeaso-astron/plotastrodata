"""Check named imports that previously worked through another module."""
from importlib import import_module

import pytest


@pytest.mark.parametrize(('consumer', 'provider', 'names'), [
    ('analysis', 'coord', 'coord2xy rel2abs xy2coord'),
    ('analysis', 'fits', 'FitsData Jy2K data2fits'),
    ('analysis', 'fitting',
     'EmceeCorner gaussfit1d gaussfit2d gaussian2d gaussian_deconvolve'),
    ('fft', 'fits', 'fits2data'),
    ('fft', 'other', 'close_figure'),
    ('fits', 'coord', 'coord2xy xy2coord'),
    ('fits', 'matrix', 'dot2d'),
    ('fits', 'noise', 'estimate_rms'),
    ('fits', 'other', 'RGIxy'),
    ('fitting', 'other', 'close_figure'),
    ('noise', 'fitting', 'EmceeCorner'),
    ('plot', 'coord', 'coord2xy get_hmdm get_min get_sec xy2coord'),
    ('plot', 'fitting', 'gaussian1d'),
    ('script', 'analysis', 'AstroData AstroFrame'),
    ('script', 'noise', 'NoiseEstimationError'),
])
def test_named_imports(consumer, provider, names):
    module = import_module(f'plotastrodata.{consumer}_utils')
    original = import_module(f'plotastrodata.{provider}_utils')
    for name in names.split():
        assert getattr(module, name) is getattr(original, name)
    with pytest.raises(AttributeError):
        _ = module.no_such_export
