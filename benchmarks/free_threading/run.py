"""Compare serial, threads and processes with regular/free-threaded controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('source', type=Path)
parser.add_argument('python312')
parser.add_argument('python315')
parser.add_argument('python315t')
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error('Choose an unused output file')
env_base = dict(os.environ, PLOTASTRO_BENCH_SOURCE=str(args.source),
                MPLBACKEND='Agg', MPLCONFIGDIR='/private/tmp/plotastro-mpl',
                OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
env_base.pop('PYTHON_GIL', None)
configs = [('python312', args.python312, None), ('python315', args.python315, None),
           ('python315t_gil', args.python315t, '1'), ('python315t', args.python315t, None)]
array_outputs = args.source / 'benchmark_outputs' / args.output.stem
array_outputs.mkdir(parents=True, exist_ok=True)
output = {'source': str(args.source), 'observations': [], 'environments': {}}
for name, python, gil in configs:
    env = dict(env_base)
    if gil:
        env['PYTHON_GIL'] = gil
    code = """import sys,sysconfig,platform,importlib.metadata as m,json
names=['numpy','scipy','pydantic','matplotlib','pillow','emcee','ptemcee','dynesty','corner','plotly','pypdf','tqdm']
print(json.dumps(dict(version=sys.version,platform=platform.platform(),
free_threaded_build=bool(sysconfig.get_config_var('Py_GIL_DISABLED')),
gil=getattr(sys,'_is_gil_enabled',lambda:True)(),
packages={k:m.version(k) for k in names})))"""
    output['environments'][name] = json.loads(subprocess.check_output([python, '-c', code],env=env,text=True))
backends = [('serial', 1), ('threads', 1), ('threads', 2), ('threads', 4), ('processes', 4)]
for workload in ['cube', 'least_squares']:
    for repeat in range(3):
        for name, python, gil in configs[::1 if repeat % 2 == 0 else -1]:
            env = dict(env_base)
            if gil:
                env['PYTHON_GIL'] = gil
            for backend, workers in backends[::1 if repeat % 2 == 0 else -1]:
                command = [python, str(HERE/'worker.py'), workload, backend, '--workers', str(workers)]
                if backend == 'serial' and repeat == 0:
                    command += ['--output-arrays', str(array_outputs/f'{name}-{workload}.npy')]
                start = time.perf_counter()
                result = subprocess.run(command, env=env, cwd=args.source,
                                        capture_output=True, text=True, timeout=90)
                if result.returncode:
                    raise RuntimeError(f'{name} {workload} {backend}: {result.stderr}\n{result.stdout}')
                row = json.loads(result.stdout)
                row.update(config=name, repeat=repeat, process_s=time.perf_counter()-start,
                           stderr=result.stderr)
                output['observations'].append(row)
                args.output.write_text(json.dumps(output, indent=2)+'\n')
            print(workload, repeat, name, 'done', flush=True)
