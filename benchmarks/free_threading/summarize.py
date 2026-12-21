"""Summarize archived parallel benchmarks without rerunning workloads."""
import json
from pathlib import Path
import statistics as stats

here = Path(__file__).resolve().parent
rows = json.loads((here/'results.json').read_text())['observations']
for workload in ['cube', 'least_squares']:
    print(workload, '(warm medians in ms; nine samples per cell)')
    for config in dict.fromkeys(r['config'] for r in rows):
        values = []
        for backend, workers in [('serial', 1), ('threads', 1), ('threads', 2),
                                  ('threads', 4), ('processes', 4)]:
            selected = [r for r in rows if r['workload'] == workload
                        and r['config'] == config and r['backend'] == backend
                        and r['workers'] == workers]
            values.append((backend, workers, round(stats.median(
                t for r in selected for t in r['warm_s'])*1000, 3)))
        print(config, values)
