"""Read archived MCMCBatch measurements without executing fits."""
import json
from pathlib import Path
import statistics as stats

here = Path(__file__).resolve().parent
for phase in ['matrix', 'fresh', 'long']:
    path = here/f'{phase}.json'
    if not path.exists():
        continue
    rows = json.loads(path.read_text())['observations']
    print(phase)
    for sampler in ['emcee', 'ptemcee']:
        print(sampler)
        for config in dict.fromkeys(r['config'] for r in rows):
            for backend in ['serial', 'thread', 'process']:
                for keep in [True, False]:
                    selected = [r for r in rows if r['config'] == config and r['backend'] == backend
                                and r['sampler'] == sampler and r['keep_samples'] == keep]
                    if not selected:
                        continue
                    first = stats.median(r['calls_s'][0] for r in selected)*1000
                    subsequent = [t for r in selected for t in r['calls_s'][1:]]
                    sizes = [r['result_sizes'][-1] for r in selected]
                    print(config, backend, 'full' if keep else 'summary',
                          'first ms', round(first, 2),
                          'subsequent ms', round(stats.median(subsequent)*1000, 2),
                          'range', round(min(subsequent)*1000, 2), round(max(subsequent)*1000, 2),
                          '3-call lifecycle ms', round(stats.median(r['lifecycle_sum_s'] for r in selected)*1000, 2),
                          'array buffers KiB', round(stats.median(s['retained_array_bytes'] for s in sizes)/1024, 3),
                          'pickle KiB', round(stats.median(s['pickled_result_bytes'] for s in sizes)/1024, 3))
