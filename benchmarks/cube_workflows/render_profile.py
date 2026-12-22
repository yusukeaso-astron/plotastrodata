"""Supplement cProfile with a pure-Python profile of the second PNG export.

The 3.12 cProfile output omits outer savefig/draw frames in this environment.
This separate diagnostic does not contribute timing or memory measurements.
"""
import argparse
import json
import os
from pathlib import Path
import profile
import runpy
import sys

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('name')
args = parser.parse_args()
source = json.loads((here/'source.json').read_text())['source_copy']
fixture = json.loads((here/'fixture.json').read_text())['path']
os.environ.update(PLOTASTRO_BENCH_SOURCE=source, PLOTASTRO_BENCH_FITS=fixture)
sys.path.insert(0, source)
from plotastrodata.plot_utils import PlotAstroData  # noqa: E402

original = PlotAstroData.savefig
calls = 0
output = here/f'{args.name}-render.prof'
if output.exists():
    parser.error('Refusing to overwrite profile')


def savefig(self, *pos, **kw):
    global calls
    calls += 1
    if calls != 2:
        return original(self, *pos, **kw)
    diagnostic = profile.Profile()
    try:
        return diagnostic.runcall(original, self, *pos, **kw)
    finally:
        diagnostic.dump_stats(str(output))


PlotAstroData.savefig = savefig
sys.argv = [str(here/'worker.py'), 'plot_fits', '--calls', '2', '--output',
            str(Path(source)/'workflow_runs'/f'{args.name}-render')]
runpy.run_path(str(here/'worker.py'), run_name='__main__')
