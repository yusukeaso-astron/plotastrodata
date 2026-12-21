"""Summarize archived MCMC timings without rerunning samplers."""
import json
from pathlib import Path
import statistics as stats

here = Path(__file__).resolve().parent
for phase in ['matrix', 'long', 'likelihood']:
    path = here/f'{phase}.json'
    if not path.exists():
        continue
    rows = json.loads(path.read_text())['observations']
    print(phase)
    for sampler in ['emcee', 'ptemcee']:
        print(sampler)
        selected = [r for r in rows if r['sampler'] == sampler]
        for config in dict.fromkeys(r['config'] for r in selected):
            for backend, workers in dict.fromkeys((r['backend'], r['workers']) for r in selected):
                group = [r for r in selected if r['config'] == config
                         and r['backend'] == backend and r['workers'] == workers]
                if not group:
                    continue
                warm = [t for r in group for t in r['warm_s']]
                print(config, backend, workers,
                      'first ms', round(stats.median(r['first_s'] for r in group)*1000, 2),
                      'warm ms', round(stats.median(warm)*1000, 2),
                      'warm min/max', round(min(warm)*1000, 2), round(max(warm)*1000, 2),
                      'parent peak MiB', round(stats.median(r['peak_parent_rss_bytes'] for r in group)/2**20, 1))
