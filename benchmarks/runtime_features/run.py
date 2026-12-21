"""Run isolated prototypes, regression suites and alternating-process timings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('copies', type=Path)
parser.add_argument('pythons', nargs=2)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error('Choose an unused output path; archived measurements are retained.')
env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR='/private/tmp/plotastro-mpl',
           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
variants = ['baseline', 'native', 'native_unconditional', 'typing312', 'typing312_fixed']
record = {'snapshot': json.loads((args.copies / 'snapshot.json').read_text()),
          'source_hashes': {}, 'environment': {}, 'tests': [], 'observations': []}
for variant in variants:
    record['source_hashes'][variant] = {
        str(p.relative_to(args.copies / variant)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((args.copies / variant / 'plotastrodata').glob('*.py'))}
for python in args.pythons:
    code = """import sys,platform,importlib.metadata as m,json
print(json.dumps(dict(version=sys.version,platform=platform.platform(),
packages={k:m.version(k) for k in ['numpy','scipy','astropy','matplotlib','pydantic','pillow','pytest']})))"""
    record['environment'][python] = json.loads(subprocess.check_output([python, '-c', code], text=True))


def save():
    args.output.write_text(json.dumps(record, indent=2)+'\n')


# Suites precede measurements so they do not contaminate timings.
for variant in variants:
    for index, python in enumerate(args.pythons):
        suite = 'tests/test_fft_utils.py' if variant == 'native_unconditional' else 'tests'
        start = time.perf_counter()
        proc = subprocess.run([python, '-m', 'pytest', '-q', suite],
                              cwd=args.copies / variant, env=env, capture_output=True, text=True)
        log = HERE / f'{variant}-python{312 if index == 0 else 315}.txt'
        log.write_text(proc.stdout + proc.stderr)
        record['tests'].append(dict(variant=variant, executable=python, suite=suite,
                                     returncode=proc.returncode, log=log.name,
                                     duration_s=time.perf_counter()-start))
        print(variant, index, 'suite exit', proc.returncode, flush=True)
        save()
        expected_failure = (variant == 'typing312'
                            or (variant == 'native_unconditional' and index == 0))
        expected_code = 1 if expected_failure else 0
        if proc.returncode != expected_code:
            raise RuntimeError(f'Unexpected suite outcome; inspect {log}')

plan = [('import', ['baseline', 'native', 'native_unconditional'], 7),
        ('fits', ['baseline', 'native'], 5),
        ('attributes', ['baseline', 'native'], 3),
        ('aliases', ['baseline', 'typing312_fixed'], 7),
        ('validation', ['baseline', 'typing312_fixed'], 3),
        ('behavior', ['baseline', 'native', 'native_unconditional'], 1),
        ('missing', ['baseline', 'native', 'native_unconditional'], 1)]
for mode, candidates, repeats in plan:
    for repeat in range(repeats):
        order = args.pythons[::1 if repeat % 2 == 0 else -1]
        for python in order:
            for variant in candidates[::1 if repeat % 2 == 0 else -1]:
                start = time.perf_counter()
                proc = subprocess.run([python, str(HERE / 'worker.py'),
                                       str(args.copies / variant), mode],
                                      cwd=args.copies / variant, env=env, capture_output=True, text=True)
                if proc.returncode:
                    raise RuntimeError(f'{mode} {variant} {python}: {proc.stderr}')
                row = json.loads(proc.stdout)
                row.update(variant=variant, repeat=repeat,
                           process_s=time.perf_counter()-start)
                record['observations'].append(row)
    print(mode, 'done', flush=True)
    save()
