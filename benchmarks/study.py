"""Standalone benchmark worker; run from repository root. No package edits."""
import contextlib
import io
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
kind = sys.argv[1]
t0 = time.perf_counter()
if kind.startswith('import:'):
    __import__('plotastrodata.' + kind.split(':')[1])
    results = {'import_s': time.perf_counter() - t0}
else:
    import numpy as np
    from plotastrodata.analysis_utils import AstroData, AstroFrame
    rng = np.random.default_rng(12345)
    shape = tuple(map(int, os.environ.get('BENCH_SHAPE', '64,96,96').split(',')))
    cube = rng.normal(size=shape)
    yaxis = np.linspace(-3, 3, shape[1])
    axis = np.linspace(-3, 3, shape[2])
    vel = np.linspace(-4, 4, shape[0]) + 0.017
    def data():
        d = AstroData(data=cube.copy(), x=axis.copy(), y=yaxis.copy(),
                      v=vel.copy(), sigma=1., beam=[2., 1., 0.])
        AstroFrame().read(d)
        return d
    if kind == 'moment':
        def work():
            d = data()
            d.moment()
            return np.nansum(d.mom0)
    elif kind == 'centering':
        def work():
            d = data()
            d.centering(includexy=False, includev=True)
            return np.nansum(d.data)
    elif kind == 'centering_legacy':
        def work():
            from scipy.interpolate import RegularGridInterpolator as RGI
            d = data()
            vnew = d.v - d.v[np.argmin(abs(d.v))]
            nv, ny, nx = d.data.shape
            a = np.empty((ny, nx, nv), dtype=d.data.dtype)
            for i in range(ny):
                for j in range(nx):
                    a[i, j] = RGI((d.v,), d.data[:, i, j],
                                  bounds_error=False, fill_value=np.nan)(vnew)
            return np.nansum(np.moveaxis(a, -1, 0))
    elif kind == 'centering_batch':
        from scipy.interpolate import RegularGridInterpolator
        def work():
            d = data()
            vnew = d.v - d.v[np.argmin(abs(d.v))]
            a = RegularGridInterpolator((d.v,), d.data, bounds_error=False,
                                        fill_value=np.nan)(vnew)
            return np.nansum(a)
    elif kind == 'fft':
        from plotastrodata.fft_utils import FftCentering
        fft_input = rng.normal(size=262144)
        transform = FftCentering(np.arange(len(fft_input), dtype=float), rfft=True)
        def work():
            return np.sum(transform.ifft(transform.fft(fft_input)))
    elif kind == 'gaussian':
        from plotastrodata.fitting_utils import gaussian1d
        x = np.linspace(-5, 5, 100000)
        def work():
            return sum(float(np.sum(gaussian1d(x, 1., 0., 2.))) for _ in range(50))
    elif kind == 'fits':
        def work():
            d = AstroData(fitsimage='example_data/test3D.fits', sigma=1.)
            AstroFrame().read(d)
            return np.nansum(d.data)
    elif kind == 'plot':
        from plotastrodata.plot_utils import PlotAstroData
        import matplotlib.pyplot as plt
        def work():
            p = PlotAstroData()
            p.add_color(data=cube[0], x=axis, y=yaxis, sigma=1.)
            for num in plt.get_fignums():
                plt.figure(num).canvas.draw()
            plt.close('all')
            return 0.
    times, checks = [], []
    for _ in range(5):
        start = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            check = work()
        times.append(time.perf_counter() - start)
        checks.append(float(check))
    results = {'first_s': times[0], 'warm_s': times[1:], 'checks': checks,
               'shape': shape}
results.update(python=platform.python_version(), kind=kind,
               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               total_s=time.perf_counter()-t0)
print(json.dumps(results))
