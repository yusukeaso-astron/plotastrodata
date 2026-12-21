"""Fresh-process timing and behavior probes for disposable source variants."""
import argparse
import contextlib
import io
import json
import platform
from pathlib import Path
import resource
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('root', type=Path)
parser.add_argument('mode', choices=['import', 'fits', 'attributes', 'aliases',
                                    'validation', 'behavior', 'missing'])
args = parser.parse_args()
sys.path.insert(0, str(args.root))
result = {'python': platform.python_version(), 'mode': args.mode}


def measured(function, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            value = function()
        times.append(time.perf_counter() - start)
    return {'first_s': times[0], 'warm_s': times[1:], 'value': value}


if args.mode == 'missing':
    import importlib.abc

    class BlockFits(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == 'plotastrodata.fits_utils':
                raise ModuleNotFoundError('blocked FITS import for prototype probe')

    sys.meta_path.insert(0, BlockFits())
    try:
        import plotastrodata.fft_utils as module
    except ModuleNotFoundError:
        result['error_at'] = 'module_import'
    else:
        try:
            module.fftfits('not-opened.fits')
        except ModuleNotFoundError:
            result['error_at'] = 'first_use'
        else:
            raise AssertionError('Blocked import unexpectedly succeeded')
elif args.mode == 'aliases':
    start = time.perf_counter()
    from plotastrodata import _input_types, _type_utils
    result['import_s'] = time.perf_counter() - start
    import numpy as np
    from typing import get_args, get_type_hints

    def identity(value: _type_utils.FloatScalar) -> _type_utils.FloatScalar:
        return value

    result['annotation_s'] = measured(lambda: len(get_type_hints(identity)))
    result['input_alias_type'] = type(_input_types.FloatInput).__name__
    result['alias_type'] = type(_type_utils.FloatScalar).__name__
    result['get_args_length'] = len(get_args(_type_utils.FloatScalar))
    result['annotation_is_alias'] = get_type_hints(identity)['return'] is _type_utils.FloatScalar
    try:
        result['isinstance_float'] = isinstance(1., _type_utils.FloatScalar)
    except TypeError:
        result['isinstance_float'] = 'TypeError'
    result['equals_underlying_union'] = _type_utils.FloatScalar == (float | np.longdouble)
    if hasattr(_type_utils.FloatScalar, '__value__'):
        start = time.perf_counter()
        resolved = _type_utils.FloatScalar.__value__
        result['resolve_alias_s'] = time.perf_counter() - start
        assert resolved == (float | np.longdouble)
    precise = np.longdouble(1) + np.finfo(np.longdouble).eps
    assert _type_utils._normalize_float(precise) is precise
    for value in [np.array(1., dtype=np.float32), np.ones(3, dtype=np.longdouble)]:
        assert _type_utils._normalize_float(value) is value
elif args.mode == 'validation':
    start = time.perf_counter()
    from plotastrodata.analysis_utils import AstroFrame
    from plotastrodata.plot_utils import Beam
    import numpy as np
    result['import_s'] = time.perf_counter() - start
    precise = np.longdouble(1) + np.finfo(np.longdouble).eps

    def validate():
        for _ in range(1000):
            frame = AstroFrame(rmax=precise, dist='2.5')
            beam = Beam(beam=[[precise, 1, 45], [None, None, None]])
            assert isinstance(frame.rmax, np.longdouble) and frame.rmax == precise
            assert type(frame.dist) is float and frame.dist == 2.5
            assert isinstance(beam.beam[0][0], np.longdouble)
        return '1000 frames and beams preserved precision and coercion'

    result.update(measured(validate))
    from pydantic import ConfigDict, TypeAdapter, ValidationError
    from plotastrodata._type_utils import ValidatedFloat
    adapter = TypeAdapter(ValidatedFloat, config=ConfigDict(arbitrary_types_allowed=True))
    result['schema'] = adapter.json_schema()
    assert adapter.validate_python(precise) is precise
    try:
        Beam(beam=[1, None, 45])
    except ValidationError:
        result['invalid_beam_rejected'] = True
    else:
        raise AssertionError('Invalid beam accepted')
else:
    start = time.perf_counter()
    import plotastrodata.fft_utils as module
    result['import_s'] = time.perf_counter() - start
    result['loaded_after_import'] = sorted(name for name in [
        'plotastrodata.fits_utils', 'plotastrodata.other_utils',
        'matplotlib.pyplot', 'astropy', 'scipy', 'pydantic'] if name in sys.modules)
    result['binding_types'] = {name: type(vars(module)[name]).__name__
                               if name in vars(module) else 'absent'
                               for name in ['fits2data', 'close_figure']}
    if args.mode == 'fits':
        import numpy as np

        def fits():
            spectrum, u, v = module.fftfits(args.root / 'example_data/test2D.fits')
            return [list(spectrum.shape), float(np.sum(abs(spectrum))),
                    float(np.sum(u)), float(np.sum(v))]

        result.update(measured(fits))
        assert 'matplotlib.pyplot' not in sys.modules
    elif args.mode == 'attributes':
        from plotastrodata.fits_utils import fits2data
        from plotastrodata.other_utils import close_figure
        assert module.fits2data is fits2data
        assert module.close_figure is close_figure

        def attributes():
            for _ in range(20000):
                _ = module.fits2data
                _ = module.close_figure
            return '40000 lookups'

        result.update(measured(attributes))
    elif args.mode == 'behavior':
        import numpy as np
        from typing import get_type_hints
        x = np.arange(7.)
        transform = module.FftCentering(x, rfft=True)
        np.testing.assert_allclose(transform.ifft(transform.fft(x)), x, atol=1e-12)
        result['loaded_after_array_fft'] = sorted(name for name in [
            'plotastrodata.fits_utils', 'plotastrodata.other_utils',
            'matplotlib.pyplot', 'astropy', 'scipy', 'pydantic'] if name in sys.modules)
        assert get_type_hints(module.fftfits)['return'] == tuple[np.ndarray, np.ndarray, np.ndarray]
        from plotastrodata.fits_utils import fits2data
        from plotastrodata.other_utils import close_figure
        assert module.fits2data is fits2data
        assert module.close_figure is close_figure
        try:
            module.no_such_export
        except AttributeError:
            result['unknown_export_rejected'] = True
        else:
            raise AssertionError('Unknown export accepted')
        # Record the semantic difference when a provider is monkeypatched.
        import plotastrodata.fits_utils as provider
        original = provider.fits2data
        def marker(*a, **kw):
            return None
        provider.fits2data = marker
        result['provider_rebinding_visible'] = module.fits2data is marker
        provider.fits2data = original
        result['array_roundtrip'] = 'passed'
result['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
result['executable'] = sys.executable
print(json.dumps(result))
