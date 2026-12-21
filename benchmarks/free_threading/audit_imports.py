"""Isolate dependency imports so one GIL-enabling extension cannot mask another."""
import argparse
import json
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('python')
parser.add_argument('source', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error('Choose an unused output file')
env = dict(os.environ, PYTHONPATH=str(args.source), MPLBACKEND='Agg',
           MPLCONFIGDIR='/private/tmp/plotastro-mpl', OPENBLAS_NUM_THREADS='1',
           OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
env.pop('PYTHON_GIL', None)
modules = ['numpy', 'scipy.interpolate', 'scipy.optimize', 'scipy.stats', 'pydantic',
           'astropy', 'corner', 'dynesty', 'emcee', 'matplotlib.pyplot', 'PIL.Image',
           'plotly.graph_objects', 'ptemcee', 'pypdf', 'skimage', 'tqdm',
           'plotastrodata.analysis_utils', 'plotastrodata.fitting_utils',
           'plotastrodata.fits_utils', 'plotastrodata.plot_utils']
rows = []
for module in modules:
    proc = subprocess.run([args.python, str(Path(__file__).with_name('import_probe.py')), module],
                          cwd=args.source, env=env, capture_output=True, text=True, timeout=90)
    if proc.returncode:
        row = {'module': module, 'status': 'process_failed', 'returncode': proc.returncode}
    else:
        row = json.loads(proc.stdout)
    row['stderr'] = proc.stderr
    rows.append(row)
    args.output.write_text(json.dumps(rows, indent=2)+'\n')
    print(module, row['status'], row.get('gil_after'), flush=True)
