"""Compare historical and production centering, sequentially in fresh processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('pythons', nargs=2)
parser.add_argument('--output', type=Path, default=Path('benchmarks/chunking_results-new.json'))
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
output = args.output.resolve()
if output.exists():
    parser.error(f'Refusing to overwrite existing results: {output}')
source_hashes = {
    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted((root / 'plotastrodata').glob('*.py'))
}
rows = []
for shape in ['64,96,96', '64,256,256']:
    env = dict(os.environ, BENCH_SHAPE=shape, MPLBACKEND='Agg',
               MPLCONFIGDIR='/private/tmp/plotastro-mpl', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    for repeat in range(3):
        for python in args.pythons[::1 if repeat % 2 == 0 else -1]:
            for kind in ['centering_legacy', 'centering'][::1 if repeat % 2 == 0 else -1]:
                out = subprocess.check_output([python, 'benchmarks/study.py', kind],
                                              cwd=root, env=env, text=True)
                row = json.loads(out)
                row['source_sha256'] = source_hashes
                row.update(shape=shape, repeat=repeat)
                rows.append(row)
    print(shape, 'done', flush=True)
    output.write_text(json.dumps(rows, indent=2)+'\n')
