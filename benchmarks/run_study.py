"""Run sequential, alternating fresh processes; save raw measurements."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

root = Path(__file__).resolve().parents[1]
env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR='/private/tmp/plotastro-mpl',
           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
parser = argparse.ArgumentParser()
parser.add_argument('pythons', nargs=2, help='Python 3.12 and 3.15 executables')
parser.add_argument('--output', type=Path, default=Path('benchmarks/results-new.json'))
args = parser.parse_args()
pythons = args.pythons
output = args.output.resolve()
if output.exists():
    parser.error(f'Refusing to overwrite existing results: {output}')
source_hashes = {
    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted((root / 'plotastrodata').glob('*.py'))
}
rows = []
for kind in ['import:analysis_utils', 'import:plot_utils', 'import:fft_utils',
             'moment', 'centering', 'centering_batch', 'fft', 'gaussian', 'fits', 'plot']:
    for repeat in range(3):
        for python in pythons[::1 if repeat % 2 == 0 else -1]:
            start = time.perf_counter()
            p = subprocess.run([python, 'benchmarks/study.py', kind], cwd=root,
                               env=env, capture_output=True, text=True)
            if p.returncode:
                print(kind, python, p.stderr, flush=True)
                raise RuntimeError('Benchmark failed; results are incomplete')
            row = json.loads(p.stdout)
            row['source_sha256'] = source_hashes
            row.update(process_s=time.perf_counter()-start, repeat=repeat)
            rows.append(row)
    print(kind, 'done', flush=True)
    output.write_text(json.dumps(rows, indent=2)+'\n')
