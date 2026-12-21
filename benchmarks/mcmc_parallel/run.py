"""Run one phase of the MCMC parallelism study in alternating fresh processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('python312')
parser.add_argument('python315t')
parser.add_argument('--phase', choices=['matrix', 'long', 'likelihood'], required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--source', type=Path, default=HERE/'source.json',
                    help='Source-copy manifest produced by prepare.py')
args = parser.parse_args()
if args.output.exists():
    parser.error('Choose an unused output path; historical measurements are retained')
snapshot = json.loads(args.source.read_text())
source = Path(snapshot['source_copy'])
for name, expected in snapshot['source_sha256'].items():
    assert hashlib.sha256((source/name).read_bytes()).hexdigest() == expected
array_folder = source/'mcmc_arrays'/args.output.stem
array_folder.mkdir(parents=True, exist_ok=True)
env_base = dict(os.environ, PLOTASTRO_BENCH_SOURCE=str(source),
                MPLBACKEND='Agg', MPLCONFIGDIR='/private/tmp/plotastro-mpl',
                OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
env_base.pop('PYTHON_GIL', None)
configs = [('python312', args.python312, None),
           ('python315t_gil', args.python315t, '1'),
           ('python315t', args.python315t, None)]
if args.phase == 'matrix':
    repeats, nsteps, fits = 3, 256, 8
    backends = [('serial', 1), ('threads', 1), ('threads', 2), ('threads', 4),
                ('processes', 2), ('processes', 4)]
elif args.phase == 'long':
    repeats, nsteps, fits = 2, 1024, 8
    backends = [('serial', 1), ('threads', 4), ('processes', 4)]
    configs = [configs[0], configs[2]]
else:
    repeats, nsteps, fits = 2, 256, 1
    backends = [('serial', 1), ('likelihood_processes', 2), ('likelihood_processes', 4)]
    configs = [configs[0], configs[2]]
record = dict(phase=args.phase, snapshot=snapshot, observations=[], environments={},
              benchmark_sha256=hashlib.sha256((HERE/'worker.py').read_bytes()).hexdigest(),
              arrays=str(array_folder))
for name, python, gil in configs:
    env = dict(env_base)
    if gil:
        env['PYTHON_GIL'] = gil
    code = """import sys,sysconfig,platform,importlib.metadata as m,json,os
print(json.dumps(dict(version=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),
free_threaded_build=bool(sysconfig.get_config_var('Py_GIL_DISABLED')),
gil=getattr(sys,'_is_gil_enabled',lambda:True)(),
packages={k:m.version(k) for k in ['numpy','scipy','emcee','ptemcee','pydantic']})))"""
    record['environments'][name] = json.loads(subprocess.check_output([python, '-c', code],env=env,text=True))
for sampler in ['emcee', 'ptemcee']:
    for repeat in range(repeats):
        for config, python, gil in configs[::1 if repeat % 2 == 0 else -1]:
            env = dict(env_base)
            if gil:
                env['PYTHON_GIL'] = gil
            for backend, workers in backends[::1 if repeat % 2 == 0 else -1]:
                command = [python, str(HERE/'worker.py'), sampler, backend,
                           '--workers', str(workers), '--nsteps', str(nsteps),
                           '--fits', str(fits), '--runs', '3']
                if backend == 'serial' and repeat == 0:
                    command += ['--arrays', str(array_folder/f'{config}-{sampler}.npz')]
                start = time.perf_counter()
                proc = subprocess.run(command, cwd=source, env=env, capture_output=True,
                                      text=True, timeout=180)
                if proc.returncode:
                    raise RuntimeError(f'{sampler} {config} {backend}: {proc.stderr}\n{proc.stdout}')
                row = json.loads(proc.stdout)
                row.update(config=config, repeat=repeat, process_s=time.perf_counter()-start,
                           stderr=proc.stderr)
                record['observations'].append(row)
                args.output.write_text(json.dumps(record, indent=2)+'\n')
            print(args.phase, sampler, repeat, config, 'done', flush=True)
