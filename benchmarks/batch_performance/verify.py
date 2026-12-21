"""Validate API benchmark rows, pool lifetimes, result modes and saved arrays."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
archives = []
reference_seeds = None
for phase, expected_count in [('matrix', 108), ('fresh', 32), ('long', 40)]:
    path = here/f'{phase}.json'
    if not path.exists():
        continue
    record = json.loads(path.read_text())
    rows = record['observations']
    assert len(rows) == expected_count, (phase, len(rows))
    keys = [(r['config'], r['sampler'], r['backend'], r['keep_samples'], r['repeat']) for r in rows]
    assert len(set(keys)) == expected_count
    assert hashlib.sha256((here/'worker.py').read_bytes()).hexdigest() == record['worker_sha256']
    source = Path(record['snapshot']['source_copy'])
    workspace = here.parents[1]
    for name, digest in record['snapshot']['source_sha256'].items():
        assert hashlib.sha256((source/name).read_bytes()).hexdigest() == digest
        assert hashlib.sha256((workspace/name).read_bytes()).hexdigest() == digest
    for row in rows:
        assert row['gil_before'] == row['gil_after'] == (row['config'] != 'python315t')
        assert row['matches_serial_exactly'] and row['input_unchanged']
        assert len(row['calls_s']) == 3
        assert all(math.isfinite(t) and t > 0 for t in row['calls_s'])
        assert not row['stderr'], row['stderr']
        assert len(row['creation_s']) == len(row['shutdown_s']) == (1 if row['reuse'] else 3)
        if row['reuse']:
            assert row['worker_identities'][0] == row['worker_identities'][1] == row['worker_identities'][2]
        if row['backend'] != 'serial':
            assert all(len(group) == row['workers'] for group in row['worker_identities'])
        if reference_seeds is None:
            reference_seeds = row['seeds']
        assert row['seeds'] == reference_seeds
        if not row['keep_samples']:
            assert all(size['visible_array_bytes'] == size['retained_array_bytes'] == 1152
                       for size in row['result_sizes'])
    for file in sorted(Path(record['arrays']).glob('*.npz')):
        config, sampler, backend, mode = file.stem.rsplit('-', 3)
        ref_phase = 'matrix' if phase == 'fresh' else phase
        ref_record = json.loads((here/f'{ref_phase}.json').read_text())
        reference = Path(ref_record['arrays'])/f'python312-{sampler}-serial-full.npz'
        with np.load(reference) as wanted, np.load(file) as actual:
            expected_keys = set(wanted.files)
            if mode == 'summary':
                expected_keys = {name for name in expected_keys
                                 if not name.endswith(('_samples', '_lnp'))}
            assert set(actual.files) == expected_keys
            for name in actual.files:
                assert actual[name].dtype == wanted[name].dtype
                np.testing.assert_array_equal(actual[name], wanted[name])
        archives.append(dict(phase=phase, file=str(file), mode=mode, sampler=sampler,
                             sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                             exactly_matches_full_serial_python312=True))
    print(phase, 'verified', len(rows), 'unique jobs')
(here/'array_validation.json').write_text(json.dumps(archives, indent=2)+'\n')
print('Saved archives verified:', len(archives))
