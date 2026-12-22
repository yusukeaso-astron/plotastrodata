"""Run sequential alternating trials and externally sample child RSS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

import psutil

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('python312')
parser.add_argument('python315')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--profile', action='store_true')
parser.add_argument('--repeats', type=int, default=3)
args = parser.parse_args()
if args.output.exists():
    parser.error('Refusing to overwrite results')
source = json.loads((here/'source.json').read_text())
fixture = json.loads((here/'fixture.json').read_text())
for name, digest in source['source_sha256'].items():
    assert hashlib.sha256((Path(source['source_copy'])/name).read_bytes()).hexdigest() == digest
folder = Path(source['source_copy'])/'workflow_runs'/args.output.stem
folder.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PLOTASTRO_BENCH_SOURCE=source['source_copy'],
           PLOTASTRO_BENCH_FITS=fixture['path'], MPLBACKEND='Agg',
           MPLCONFIGDIR='/private/tmp/plotastro-mpl', OPENBLAS_NUM_THREADS='1',
           OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
env.pop('PYTHON_GIL', None)
configs = [('python312', args.python312), ('python315', args.python315)]
record = dict(source=source, fixture=fixture, observations=[], environments={},
              runner_psutil=psutil.__version__, rss_poll_interval_s=.02,
              worker_sha256=hashlib.sha256((here/'worker.py').read_bytes()).hexdigest())
for name, python in configs:
    code = """import sys,platform,sysconfig,importlib.metadata as m,json
jit=getattr(sys,'_jit',None)
print(json.dumps(dict(version=sys.version,platform=platform.platform(),
free_threaded_build=bool(sysconfig.get_config_var('Py_GIL_DISABLED')),
gil=getattr(sys,'_is_gil_enabled',lambda:True)(),jit_enabled=bool(jit and jit.is_enabled()),
packages={k:m.version(k) for k in ['numpy','scipy','astropy','matplotlib','pydantic','pillow']})))"""
    record['environments'][name] = json.loads(subprocess.check_output([python,'-c',code],env=env,text=True))


def read_lines(pipe, events):
    for line in pipe:
        events.put(line)


for repeat in range(1 if args.profile else args.repeats):
    kinds = ['analysis', 'analysis_tiled', 'plot_fits', 'plot_array', 'plot_selected']
    for kind in kinds[::1 if repeat % 2 == 0 else -1]:
        for config, python in configs[::1 if repeat % 2 == 0 else -1]:
            destination = folder/f'{config}-{kind}-{repeat}'
            command = [python, str(here/'worker.py'), kind, '--output', str(destination)]
            profile = here/f'{config}-{kind}.prof'
            if args.profile:
                if profile.exists():
                    raise RuntimeError(f'Profile already exists: {profile}')
                command += ['--profile', str(profile)]
            events = queue.Queue()
            stderr_path = folder/f'{config}-{kind}-{repeat}.stderr'
            start = time.perf_counter()
            with stderr_path.open('w') as stderr:
                proc = subprocess.Popen(command, env=env, cwd=source['source_copy'],
                                        stdout=subprocess.PIPE, stderr=stderr, text=True)
                reader = threading.Thread(target=read_lines, args=(proc.stdout, events))
                reader.start()
                monitored = psutil.Process(proc.pid)
                samples, lines, rows = [], [], []
                active_call, active_stage = -1, 'startup'
                while reader.is_alive() or proc.poll() is None or not events.empty():
                    if time.perf_counter()-start > 180:
                        proc.kill()
                        raise TimeoutError(command)
                    while not events.empty():
                        line = events.get_nowait()
                        lines.append(line)
                        try:
                            value = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        rows.append(value)
                        if value.get('event') == 'begin':
                            active_call, active_stage = value['call'], value['stage']
                        elif value.get('event') == 'end':
                            active_stage = 'between'
                    try:
                        samples.append(dict(elapsed_s=time.perf_counter()-start,
                                            rss_bytes=monitored.memory_info().rss,
                                            call=active_call, stage=active_stage))
                    except psutil.NoSuchProcess:
                        pass
                    time.sleep(.02)
                reader.join()
                returncode = proc.wait()
            (folder/f'{config}-{kind}-{repeat}.stdout').write_text(''.join(lines))
            if returncode:
                raise RuntimeError(f'{config} {kind}: {stderr_path.read_text()}')
            result = next(r for r in rows if r['event'] == 'result')
            result.update(config=config, repeat=repeat, process_s=time.perf_counter()-start,
                          events=[r for r in rows if r['event'] != 'result'],
                          rss_samples=samples, artifacts=str(destination),
                          stderr=stderr_path.read_text(), profiled=args.profile)
            record['observations'].append(result)
            args.output.write_text(json.dumps(record,indent=2)+'\n')
            print(config, kind, repeat, 'done', flush=True)
