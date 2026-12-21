"""Collect extra startup samples to investigate the initial typing timing spread."""
import argparse
import json
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('copies', type=Path)
parser.add_argument('pythons', nargs=2)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error('Choose an unused output file')
here = Path(__file__).resolve().parent
env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR='/private/tmp/plotastro-mpl',
           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
rows = []
for repeat in range(7):
    for python in args.pythons[::1 if repeat % 2 == 0 else -1]:
        for variant in ['baseline', 'typing312_fixed'][::1 if repeat % 2 == 0 else -1]:
            data = subprocess.check_output([python, str(here / 'worker.py'),
                                            str(args.copies / variant), 'validation'],
                                           cwd=args.copies / variant, env=env, text=True)
            row = json.loads(data)
            row.update(variant=variant, repeat=repeat)
            rows.append(row)
    print('Repeat', repeat + 1, 'done', flush=True)
args.output.write_text(json.dumps(rows, indent=2)+'\n')
