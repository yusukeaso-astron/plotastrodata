"""Validate archived measurements, source fingerprints and complete chains."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
summary = []
for phase, count in [('matrix', 108), ('long', 24), ('likelihood', 24)]:
    record = json.loads((here/f'{phase}.json').read_text())
    rows = record['observations']
    assert len(rows) == count
    keys = [(r['config'], r['sampler'], r['backend'], r['workers'], r['repeat']) for r in rows]
    assert len(set(keys)) == count
    assert hashlib.sha256((here/'worker.py').read_bytes()).hexdigest() == record['benchmark_sha256']
    source = Path(record['snapshot']['source_copy'])
    workspace = here.parents[1]
    for name, expected in record['snapshot']['source_sha256'].items():
        assert hashlib.sha256((source/name).read_bytes()).hexdigest() == expected
        assert hashlib.sha256((workspace/name).read_bytes()).hexdigest() == expected
    for row in rows:
        assert row['matches_serial_exactly'] and row['input_unchanged']
        assert row['gil_before'] == row['gil_after'] == (row['config'] != 'python315t')
        assert row['free_threaded_build'] == row['config'].startswith('python315t')
        assert len(row['warm_s']) == 2
        assert all(math.isfinite(t) and t > 0 for t in [row['first_s'], *row['warm_s']])
        assert not row['stderr'], row['stderr']
        if row['backend'] == 'processes':
            assert len(row['worker_peak_rss_bytes']) == row['workers']
    arrays = Path(record['arrays'])
    for sampler in ['emcee', 'ptemcee']:
        baseline = arrays/f'python312-{sampler}.npz'
        with np.load(baseline) as reference:
            for file in sorted(arrays.glob(f'*-{sampler}.npz')):
                exact, differences = True, {}
                with np.load(file) as actual:
                    assert set(actual.files) == set(reference.files)
                    for name in reference.files:
                        assert actual[name].shape == reference[name].shape
                        assert actual[name].dtype == reference[name].dtype
                        equal = np.array_equal(actual[name], reference[name], equal_nan=True)
                        exact = exact and equal
                        if not equal:
                            differences[name] = float(np.nanmax(abs(actual[name] - reference[name])))
                summary.append(dict(phase=phase, sampler=sampler, file=str(file),
                                    sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                    exactly_matches_python312=bool(exact), differences=differences))
    print(phase, count, 'unique jobs; within-environment equality, GIL and worker counts verified')
(here/'array_validation.json').write_text(json.dumps(summary, indent=2)+'\n')
print('Cross-build archives exactly matching Python 3.12:', sum(r['exactly_matches_python312'] for r in summary), '/', len(summary))
