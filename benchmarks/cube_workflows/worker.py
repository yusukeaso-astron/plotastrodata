"""Isolated workflow worker; event output supports external RSS sampling."""
import argparse
import cProfile
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('kind', choices=['analysis', 'analysis_tiled', 'plot_fits',
                                     'plot_array', 'plot_selected'])
parser.add_argument('--calls', type=int, default=2)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--profile', type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, os.environ['PLOTASTRO_BENCH_SOURCE'])
fixture = os.environ['PLOTASTRO_BENCH_FITS']


def emit(**value):
    print(json.dumps(value), flush=True)


records = []
call = -1


def stage(name, work):
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    emit(event='begin', call=call, stage=name)
    start = time.perf_counter()
    value = work()
    elapsed = time.perf_counter()-start
    row = dict(stage=name, seconds=elapsed, hwm_before_bytes=before,
               hwm_after_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    records.append(row)
    emit(event='end', call=call, **row)
    return value


def imports():
    global np, AstroData, AstroFrame, PlotAstroData, plt
    import numpy as np
    from plotastrodata.analysis_utils import AstroData, AstroFrame
    if args.kind.startswith('plot'):
        from plotastrodata.plot_utils import PlotAstroData
        import matplotlib.pyplot as plt


stage('imports', imports)


def load():
    d = AstroData(fitsimage=fixture, sigma=.02)
    AstroFrame().read(d)
    return d


def payload(d, selected=False):
    step = 8 if selected else 1
    return dict(data=d.data[::step], x=d.x, y=d.y, v=d.v[::step],
                sigma=d.sigma, beam=d.beam, bunit=d.bunit, center=d.center)


source = None
if args.kind in ['plot_array', 'plot_selected']:
    source = stage('preload', load)
    if args.kind == 'plot_selected':
        # Retain only the displayed channels after the same full public read.
        small = payload(source, True)
        small['data'] = small['data'].copy()
        source = small
        gc.collect()
    else:
        source = payload(source)


def tiled_moment(d):
    outputs = [np.empty(d.data.shape[1:], dtype=np.result_type(d.data, float))
               for _ in range(3)]
    for y0 in range(0, d.data.shape[1], 32):
        slab = AstroData(data=d.data[:, y0:y0+32], v=d.v, sigma=d.sigma)
        slab.dv = d.dv
        slab.moment()
        for dest, name in zip(outputs, ['mom0', 'mom1', 'mom2']):
            dest[y0:y0+32] = getattr(slab, name)
    d.mom0, d.mom1, d.mom2 = outputs
    d.sigma_mom0 = slab.sigma_mom0


runs = []
profile = cProfile.Profile() if args.profile else None
for call in range(args.calls):
    records = []
    if profile and call == args.calls-1:
        profile.enable()
    if args.kind.startswith('analysis'):
        d = stage('read', load)
        stage('centering', lambda: d.centering(includexy=False, includev=True))
        stage('moment', lambda: tiled_moment(d) if args.kind == 'analysis_tiled' else d.moment())
    else:
        plot = stage('panels', lambda: PlotAstroData(
            **({'fitsimage': fixture} if args.kind == 'plot_fits' else {'v': source['v']}),
            vskip=1 if args.kind == 'plot_selected' else 8,
            nrows=4, ncols=4, figsize=(12, 12), dpi=100, rmax=3.8))
        inputs = dict(fitsimage=fixture, sigma=.02) if args.kind == 'plot_fits' else source
        stage('color', lambda: plot.add_color(**inputs, stretch='asinh', stretchscale=.05,
                                              vmin=-.04, vmax=.85, cblabel='Jy/beam'))
        stage('contour', lambda: plot.add_contour(**inputs, colors='white',
                                                  levels=[3, 6, 12], linewidths=.45))
        stage('axes', lambda: plot.set_axis(title='Synthetic spectral-line channel maps',
                                             grid={}, xlabel='Offset (arcsec)', ylabel='Offset (arcsec)'))
        image_path = args.output/f'channels-{call}.png'
        stage('save_png', lambda: plot.savefig(image_path, show=False))
    if profile and call == args.calls-1:
        profile.disable()
    # Validation and artifact export are not timed or profiled.
    stages = list(records)
    if args.kind.startswith('analysis'):
        arrays = dict(mom0=d.mom0, mom1=d.mom1, mom2=d.mom2, v=d.v,
                      sigma_mom0=np.asarray(d.sigma_mom0))
        np.savez(args.output/f'moments-{call}.npz', **arrays)
        checks = {name: dict(dtype=str(a.dtype), shape=a.shape,
                            sha256=hashlib.sha256(a.tobytes()).hexdigest())
                  for name, a in arrays.items()}
        del arrays, d
    else:
        from PIL import Image
        with Image.open(image_path) as im:
            rgba = np.asarray(im.convert('RGBA'))
            checks = dict(shape=rgba.shape, rgba_sha256=hashlib.sha256(rgba.tobytes()).hexdigest(),
                          png_bytes=image_path.stat().st_size)
        del rgba, plot, inputs
        assert not plt.get_fignums()
    gc.collect()
    runs.append(dict(call=call, stages=stages,
                     workflow_s=sum(r['seconds'] for r in stages), checks=checks))
if profile:
    profile.dump_stats(args.profile)
emit(event='result', kind=args.kind, python=platform.python_version(), runs=runs,
     peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
     gil=getattr(sys, '_is_gil_enabled', lambda: True)())
