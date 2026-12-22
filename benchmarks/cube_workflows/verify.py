"""Verify hashes and exact scientific/image agreement for the workload study."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
record = json.loads((here/'timings.json').read_text())
assert len(record['observations']) == 30
assert len({(r['config'],r['kind'],r['repeat']) for r in record['observations']}) == 30
assert hashlib.sha256((here/'worker.py').read_bytes()).hexdigest() == record['worker_sha256']
for name, digest in record['source']['source_sha256'].items():
    for base in [here.parents[1], Path(record['source']['source_copy'])]:
        assert hashlib.sha256((base/name).read_bytes()).hexdigest() == digest
assert hashlib.sha256(Path(record['fixture']['path']).read_bytes()).hexdigest() == record['fixture']['sha256']
refs = {False: next(r for r in record['observations'] if r['config']=='python312' and r['kind']=='analysis'),
        True: next(r for r in record['observations'] if r['config']=='python312' and r['kind']=='plot_fits')}
validation = []
rows = [dict(r, phase='timed') for r in record['observations']]
profiles = json.loads((here/'profile_runs.json').read_text())
assert profiles['worker_sha256'] == record['worker_sha256']
assert len(profiles['observations']) == 10
rows += [dict(r, phase='cProfile') for r in profiles['observations']]
render = [json.loads(line) for line in (here/'python312-render.stdout').read_text().splitlines()
          if line.startswith('{')]
render = next(r for r in render if r['event']=='result')
rows.append(dict(render, config='python312', repeat=0, phase='profile-render', stderr='',
                 artifacts=str(Path(record['source']['source_copy'])/'workflow_runs'/'python312-render')))
for row in rows:
    assert row['gil'] and not row['stderr'], row['stderr']
    assert len(row['runs']) == 2
    plot = row['kind'].startswith('plot')
    base = Path(refs[plot]['artifacts'])
    for run in row['runs']:
        assert all(stage['seconds'] > 0 for stage in run['stages'])
        folder = Path(row['artifacts'])
        if plot:
            path = folder/f'channels-{run["call"]}.png'
            with Image.open(base/'channels-0.png') as ref, Image.open(path) as actual:
                wanted, value = np.asarray(ref.convert('RGBA')), np.asarray(actual.convert('RGBA'))
                np.testing.assert_array_equal(value, wanted)
                assert hashlib.sha256(value.tobytes()).hexdigest() == run['checks']['rgba_sha256']
        else:
            path = folder/f'moments-{run["call"]}.npz'
            with np.load(base/'moments-0.npz') as ref, np.load(path) as actual:
                assert set(actual.files) == set(ref.files)
                for key in actual.files:
                    assert actual[key].dtype == ref[key].dtype
                    np.testing.assert_array_equal(actual[key], ref[key])
                    assert hashlib.sha256(actual[key].tobytes()).hexdigest() == run['checks'][key]['sha256']
        validation.append(dict(config=row['config'], kind=row['kind'], repeat=row['repeat'],
                               phase=row['phase'], call=run['call'], file=str(path),
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest(), exact_match=True))
(here/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
print(f'Verified all {len(validation)} outputs (60 timed, 22 diagnostic), including exact arrays/dtypes and RGBA images; source/fixture hashes match.')
